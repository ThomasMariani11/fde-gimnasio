"""Motor LLM base - Asistente de WhatsApp del gimnasio (Preentrega 2).

Recibe el mensaje de un socio y su teléfono, llama a un modelo de Groq,
valida la salida contra el contrato Salida (Pydantic), reintenta una vez si
la validación falla y devuelve un Resultado estructurado con métricas
(tokens, costo, latencia).

Basado en la plantilla del curso (caso TiendaSur), adaptado al gimnasio.

Uso:
    python src/motor.py "¿A qué hora hay spinning el jueves?" --tel +5493511234567
    python src/motor.py --lote consultas.json --csv resultados/mediciones.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from datetime import date
from enum import Enum
from pathlib import Path
from typing import Any

import groq
from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

load_dotenv()

RUTA_PROMPT = Path(__file__).parent / "prompts" / "clasificar_mensaje.txt"
MODELO_POR_DEFECTO = "openai/gpt-oss-20b"
MAX_REINTENTOS = 1  # reintentos ante salida inválida (total de intentos = 1 + MAX_REINTENTOS)


# ---------------------------------------------------------------- Contrato

class Intencion(str, Enum):
    CONSULTA_PRECIO = "consulta_precio"
    HORARIO_CLASE = "horario_clase"
    ENVIO_COMPROBANTE = "envio_comprobante"
    VENCIMIENTO_CUOTA = "vencimiento_cuota"
    OTRA = "otra"


class Entrada(BaseModel):
    mensaje: str = Field(..., min_length=3, max_length=1000,
                         description="Texto que escribe el socio por WhatsApp")
    telefono: str = Field(..., pattern=r"^\+549\d{10}$",
                          description="Teléfono del socio en formato +549XXXXXXXXXX")

    @field_validator("mensaje")
    @classmethod
    def limpiar_espacios(cls, v: str) -> str:
        return " ".join(v.split())


class DatosPago(BaseModel):
    monto: float | None = Field(default=None, gt=0, le=1_000_000,       # regla: rango
                                description="Monto en pesos")
    fecha: date | None = Field(default=None, description="Fecha de la transferencia")
    numero_operacion: str | None = Field(default=None,                   # regla: patrón
                                         pattern=r"^[A-Za-z0-9-]{4,30}$")
    titular: str | None = Field(default=None, min_length=3, max_length=80)

    @field_validator("fecha")
    @classmethod
    def fecha_no_futura(cls, v: date | None) -> date | None:            # regla de negocio
        if v is not None and v > date.today():
            raise ValueError("la fecha de la transferencia no puede ser futura")
        return v


class Salida(BaseModel):
    intencion: Intencion                                  # regla: valores permitidos (Enum)
    datos_pago: DatosPago | None = None
    respuesta_sugerida: str = Field(..., min_length=10,   # regla: largo mínimo y máximo
                                    max_length=600)
    requiere_humano: bool
    confianza: float = Field(..., ge=0, le=1)             # regla: rango 0 a 1

    @model_validator(mode="after")
    def coherencia_pago(self) -> "Salida":                # regla cruzada entre campos
        if self.intencion == Intencion.ENVIO_COMPROBANTE:
            if self.datos_pago is None:
                raise ValueError("si la intención es envio_comprobante, datos_pago es obligatorio")
            if not self.requiere_humano:
                raise ValueError("un comprobante siempre requiere aprobación humana (requiere_humano debe ser true)")
        elif self.datos_pago is not None:
            raise ValueError("datos_pago solo corresponde a la intención envio_comprobante")
        return self


class Metricas(BaseModel):
    input_tokens: int
    output_tokens: int
    costo_usd: float | None
    latencia_ms: float
    intentos: int


class ErrorCampo(BaseModel):
    campo: str
    mensaje: str
    tipo: str


class Resultado(BaseModel):
    ok: bool
    salida: Salida | None = None
    error: dict[str, Any] | None = None
    metricas: Metricas | None = None


# ---------------------------------------------------------------- Utilidades

def errores_de_validacion(e: ValidationError) -> list[ErrorCampo]:
    """Convierte un ValidationError en una lista estructurada (campo, mensaje, tipo)."""
    return [
        ErrorCampo(
            campo=".".join(str(p) for p in err["loc"]) or "(raiz)",
            mensaje=err["msg"],
            tipo=err["type"],
        )
        for err in e.errors()
    ]


def extraer_json(texto: str) -> Any:
    """Quita cercos ```json ... ``` si el modelo los agrega, y parsea."""
    limpio = re.sub(r"^```(?:json)?\s*|\s*```$", "", texto.strip())
    return json.loads(limpio)


def costo_usd(input_tokens: int, output_tokens: int) -> float | None:
    """Costo con los precios del .env (copiados de la página de precios del proveedor)."""
    p_in = os.getenv("PRECIO_INPUT_USD_POR_MTOK")
    p_out = os.getenv("PRECIO_OUTPUT_USD_POR_MTOK")
    if not p_in or not p_out:
        return None
    return round((input_tokens * float(p_in) + output_tokens * float(p_out)) / 1_000_000, 8)


_cliente: groq.Groq | None = None


def cliente() -> groq.Groq:
    global _cliente
    if _cliente is None:
        _cliente = groq.Groq()  # lee GROQ_API_KEY del entorno
    return _cliente


def llamar_modelo(system: str, mensajes: list[dict]) -> tuple[str, dict]:
    t0 = time.perf_counter()
    resp = cliente().chat.completions.create(
        model=os.getenv("GROQ_MODEL") or MODELO_POR_DEFECTO,
        max_tokens=800,
        temperature=0,
        messages=[{"role": "system", "content": system}] + mensajes,
    )
    latencia = (time.perf_counter() - t0) * 1000
    texto = resp.choices[0].message.content or ""
    uso = {
        "input_tokens": resp.usage.prompt_tokens if resp.usage else 0,
        "output_tokens": resp.usage.completion_tokens if resp.usage else 0,
        "latencia_ms": latencia,
    }
    return texto, uso


# ---------------------------------------------------------------- Motor

def procesar(mensaje: str, telefono: str) -> Resultado:
    # 1) Validar la entrada antes de gastar tokens
    try:
        entrada = Entrada(mensaje=mensaje, telefono=telefono)
    except ValidationError as e:
        return Resultado(ok=False, error={
            "codigo": "ENTRADA_INVALIDA",
            "errores": [x.model_dump() for x in errores_de_validacion(e)],
        })

    if not os.getenv("GROQ_API_KEY"):
        return _error_api("SIN_CLAVE", "Falta GROQ_API_KEY: copiá .env.example como .env y completá la clave.")

    system = RUTA_PROMPT.read_text(encoding="utf-8")
    payload = {**entrada.model_dump(), "fecha_hoy": date.today().isoformat()}
    mensajes = [{"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]
    total_in = total_out = 0
    latencia_total = 0.0
    ultimos_errores: list[ErrorCampo] = []

    for intento in range(1 + MAX_REINTENTOS):
        # 2) Llamada real con manejo de errores de la API
        try:
            texto, uso = llamar_modelo(system, mensajes)
        except groq.RateLimitError as e:
            return _error_api("LIMITE_DE_USO", str(e))
        except groq.APIConnectionError as e:
            return _error_api("SIN_CONEXION", str(e))
        except groq.APIStatusError as e:
            return _error_api(f"HTTP_{e.status_code}", str(e))
        except groq.APIError as e:
            return _error_api("ERROR_API", str(e))
        except groq.GroqError as e:  # p. ej. el cliente no se pudo crear
            return _error_api("ERROR_CLIENTE", str(e))

        total_in += uso["input_tokens"]
        total_out += uso["output_tokens"]
        latencia_total += uso["latencia_ms"]

        # 3) Validar la salida contra el contrato
        try:
            salida = Salida.model_validate(extraer_json(texto))
        except (json.JSONDecodeError, ValidationError) as e:
            if isinstance(e, ValidationError):
                ultimos_errores = errores_de_validacion(e)
            else:
                ultimos_errores = [ErrorCampo(campo="(raiz)",
                                              mensaje="La salida no es JSON válido",
                                              tipo="json_invalid")]
            print(f"[intento {intento + 1}] salida inválida: "
                  + "; ".join(f"{x.campo}: {x.mensaje}" for x in ultimos_errores),
                  file=sys.stderr)
            # Autocorrección: le devolvemos el error estructurado al modelo
            mensajes.append({"role": "assistant", "content": texto})
            mensajes.append({"role": "user", "content": (
                "Tu respuesta no cumple el contrato. Errores: "
                + json.dumps([x.model_dump() for x in ultimos_errores], ensure_ascii=False)
                + ". Respondé de nuevo SOLO con el JSON corregido.")})
            continue

        metricas = Metricas(
            input_tokens=total_in,
            output_tokens=total_out,
            costo_usd=costo_usd(total_in, total_out),
            latencia_ms=round(latencia_total, 1),
            intentos=intento + 1,
        )
        return Resultado(ok=True, salida=salida, metricas=metricas)

    # 4) Agotados los reintentos: error estructurado, nunca un traceback
    return Resultado(ok=False, error={
        "codigo": "SALIDA_INVALIDA",
        "errores": [x.model_dump() for x in ultimos_errores],
    }, metricas=Metricas(input_tokens=total_in, output_tokens=total_out,
                         costo_usd=costo_usd(total_in, total_out),
                         latencia_ms=round(latencia_total, 1),
                         intentos=1 + MAX_REINTENTOS))


def _error_api(codigo: str, detalle: str) -> Resultado:
    return Resultado(ok=False, error={"codigo": codigo, "detalle": detalle[:300]})


def extraccion_correcta(salida: Salida | None, esperado: dict | None) -> bool | None:
    """KPI técnico: ¿monto, fecha y titular extraídos coinciden con lo esperado?"""
    if not esperado:
        return None
    if salida is None or salida.datos_pago is None:
        return False
    d = salida.datos_pago
    return (
        d.monto == esperado.get("monto")
        and (d.fecha.isoformat() if d.fecha else None) == esperado.get("fecha")
        and (d.titular or "").strip().lower() == (esperado.get("titular") or "").strip().lower()
    )


# ---------------------------------------------------------------- CLI

def _cli() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Motor LLM del asistente del gimnasio")
    ap.add_argument("mensaje", nargs="?", help="Mensaje del socio")
    ap.add_argument("--tel", dest="telefono", default="+5493510000000",
                    help="Teléfono del socio (+549XXXXXXXXXX)")
    ap.add_argument("--lote", help="JSON con una lista de {mensaje, telefono, esperado_pago?}")
    ap.add_argument("--csv", help="Ruta del CSV donde guardar la tabla de medición")
    ap.add_argument("--prompt", help="Ruta a otro archivo de prompt (para probar errores)")
    ap.add_argument("--tabla", action="store_true",
                    help="En vez del JSON de cada consulta, muestra una tabla compacta")
    args = ap.parse_args()

    global RUTA_PROMPT
    if args.prompt:
        RUTA_PROMPT = Path(args.prompt)

    if args.lote:
        items = json.loads(Path(args.lote).read_text(encoding="utf-8"))
    elif args.mensaje:
        items = [{"mensaje": args.mensaje, "telefono": args.telefono}]
    else:
        ap.error("Pasá un mensaje o --lote")

    filas = []
    for i, it in enumerate(items, 1):
        r = procesar(it["mensaje"], it.get("telefono", args.telefono))
        if not args.tabla:
            print(f"--- consulta {i} ---")
            print(r.model_dump_json(indent=2, exclude_none=True))
        m = r.metricas
        ext = extraccion_correcta(r.salida, it.get("esperado_pago"))
        filas.append({
            "#": i,
            "consulta": it["mensaje"][:60],
            "valido": r.ok,
            "intencion": r.salida.intencion.value if r.salida else (r.error or {}).get("codigo"),
            "tokens_in": m.input_tokens if m else "",
            "tokens_out": m.output_tokens if m else "",
            "costo_usd": (f"{m.costo_usd:.6f}" if m and m.costo_usd is not None else ""),
            "latencia_ms": m.latencia_ms if m else "",
            "intentos": m.intentos if m else "",
            "extraccion_correcta": "" if ext is None else ext,
        })

    if args.tabla:
        _imprimir_tabla(filas)
    sys.stdout.flush()  # que la salida normal aparezca antes que el resumen (stderr)
    if args.csv and filas:
        _guardar_csv(Path(args.csv), filas)


def _imprimir_tabla(filas: list[dict]) -> None:
    """Tabla compacta para leer (o capturar) en la terminal."""
    print(f"{'#':>2}  {'Consulta':<42} {'Valido':<6} {'Intencion':<18} "
          f"{'Tok in/out':>10} {'Costo USD':>10} {'Lat. ms':>8}")
    print("-" * 104)
    for f in filas:
        consulta = f["consulta"] if len(f["consulta"]) <= 42 else f["consulta"][:41] + "…"
        print(f"{f['#']:>2}  {consulta:<42} {('Si' if f['valido'] else 'No'):<6} "
              f"{str(f['intencion']):<18} {str(f['tokens_in']) + '/' + str(f['tokens_out']):>10} "
              f"{f['costo_usd']:>10} {f['latencia_ms']:>8}")


def _guardar_csv(ruta: Path, filas: list[dict]) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with open(ruta, "w", newline="", encoding="utf-8-sig") as f:  # con BOM para que Excel muestre bien los acentos
        w = csv.DictWriter(f, fieldnames=list(filas[0].keys()))
        w.writeheader()
        w.writerows(filas)

    validas = [f for f in filas if f["valido"]]
    def prom(col: str) -> float | None:
        vals = [float(f[col]) for f in validas if f[col] != ""]
        return sum(vals) / len(vals) if vals else None

    print(f"\nTabla guardada en {ruta}", file=sys.stderr)
    print("Promedios (consultas válidas):", file=sys.stderr)
    for col in ("tokens_in", "tokens_out", "costo_usd", "latencia_ms"):
        v = prom(col)
        print(f"  {col:12s}: {'-' if v is None else round(v, 6)}", file=sys.stderr)
    print(f"  tasa válida : {100 * len(validas) / len(filas):.0f}%", file=sys.stderr)
    ext = [f["extraccion_correcta"] for f in filas if f["extraccion_correcta"] != ""]
    if ext:
        print(f"  extracción correcta (KPI técnico, meta >= 95%): "
              f"{100 * sum(1 for x in ext if x) / len(ext):.0f}% de {len(ext)}", file=sys.stderr)


if __name__ == "__main__":
    _cli()
