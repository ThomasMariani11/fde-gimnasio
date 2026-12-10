"""Prueba las reglas del contrato Pydantic sin llamar al modelo (no necesita API key).

Uso:
    python src/probar_contrato.py
"""
import sys

from pydantic import ValidationError

from motor import Entrada, Salida, errores_de_validacion

sys.stdout.reconfigure(encoding="utf-8")


def mostrar_errores(titulo: str, fn) -> None:
    print(f"\n== {titulo} ==")
    try:
        fn()
        print("OK (sin errores)")
    except ValidationError as e:
        for err in errores_de_validacion(e):
            print(f"campo={err.campo} | tipo={err.tipo} | {err.mensaje}")


# 1) Salida válida, con coerción: la confianza llega como texto y se convierte a número
s = Salida.model_validate({
    "intencion": "envio_comprobante",
    "datos_pago": {"monto": "45000", "fecha": "2026-12-09",
                   "numero_operacion": "100231", "titular": "Laura Gómez"},
    "respuesta_sugerida": "¡Gracias! Recepción va a verificar tu transferencia.",
    "requiere_humano": True,
    "confianza": "0.9",
})
print("== Salida válida ==")
print(s.model_dump_json(indent=2))

# 2) Intención inventada, respuesta corta, bool inválido y confianza fuera de rango
mostrar_errores("Campos inválidos", lambda: Salida.model_validate({
    "intencion": "reclamo",
    "respuesta_sugerida": "ok",
    "requiere_humano": "quizas",
    "confianza": 1.7,
}))

# 3) Monto negativo, fecha futura y número de operación con formato inválido
mostrar_errores("Datos de pago inválidos", lambda: Salida.model_validate({
    "intencion": "envio_comprobante",
    "datos_pago": {"monto": -500, "fecha": "2099-01-01",
                   "numero_operacion": "op #1", "titular": "Laura Gómez"},
    "respuesta_sugerida": "Recepción va a verificar tu pago.",
    "requiere_humano": True,
    "confianza": 0.8,
}))

# 4) Regla cruzada: un comprobante sin aprobación humana
mostrar_errores("Comprobante sin aprobación humana", lambda: Salida.model_validate({
    "intencion": "envio_comprobante",
    "datos_pago": {"monto": 45000},
    "respuesta_sugerida": "Listo, ya quedó acreditado tu pago.",
    "requiere_humano": False,
    "confianza": 0.9,
}))

# 5) Entrada: teléfono con formato inválido y mensaje vacío
mostrar_errores("Entrada inválida", lambda: Entrada(mensaje="  ", telefono="351-1234"))
