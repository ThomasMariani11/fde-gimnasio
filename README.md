# fde-gimnasio

Asistente de IA para la gestión de socios de un gimnasio. Proyecto integrador del curso **Forward Deployed Engineer** (Coderhouse).

**Pre-Entrega 2: motor LLM base.** Recibe el mensaje de WhatsApp de un socio, lo clasifica con un modelo de lenguaje real (Groq), valida la respuesta con Pydantic y devuelve tokens, costo y latencia de cada llamada.

## Estructura

```
fde-gimnasio/
├── .env.example            # nombres de las variables (sin valores)
├── .gitignore              # incluye .env
├── README.md
├── requirements.txt
├── consultas.json          # las 5 consultas de prueba
├── resultados/             # tabla de medición (CSV)
└── src/
    ├── motor.py            # contrato Pydantic + llamada al modelo + medición + errores
    ├── probar_contrato.py  # prueba las reglas del contrato sin llamar al modelo
    └── prompts/
        ├── clasificar_mensaje.txt   # prompt de sistema (plantilla separada)
        ├── prompt_malo.txt          # fuerza un error: pide texto libre en vez de JSON
        └── prompt_campo_invalido.txt # fuerza un error: JSON con campos fuera de contrato
```

## Cómo correrlo (desde un clon limpio, en Windows / PowerShell)

1. Crear el entorno virtual e instalar dependencias:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. Copiar `.env.example` como `.env` y completar `GROQ_API_KEY` (y los precios del modelo, desde https://groq.com/pricing):
   ```powershell
   Copy-Item .env.example .env
   ```
3. Probar el contrato (no necesita clave):
   ```powershell
   python src/probar_contrato.py
   ```
4. Una consulta:
   ```powershell
   python src/motor.py "¿A qué hora hay spinning el jueves?" --tel +5493511234567
   ```
5. Las 5 consultas de medición, con la tabla y los promedios:
   ```powershell
   python src/motor.py --lote consultas.json --csv resultados/mediciones.csv
   ```
   Con `--tabla` se muestra una tabla compacta en lugar del JSON de cada consulta.

## Contrato de datos

**Entrada**
- `mensaje`: texto de 3 a 1000 caracteres (se normalizan los espacios).
- `telefono`: formato `+549XXXXXXXXXX`.

**Salida**
- `intencion`: `consulta_precio` | `horario_clase` | `envio_comprobante` | `vencimiento_cuota` | `otra`.
- `datos_pago` (solo para `envio_comprobante`): `monto` mayor a 0, `fecha` no futura, `numero_operacion` con formato alfanumérico de 4 a 30 caracteres y `titular`.
- `respuesta_sugerida`: de 10 a 600 caracteres.
- `requiere_humano`: booleano.
- `confianza`: número entre 0 y 1.

**Regla cruzada:** si la intención es `envio_comprobante`, `datos_pago` es obligatorio y `requiere_humano` debe ser `true`. Un pago nunca se da por acreditado sin que recepción lo apruebe.

## Manejo de errores

- **Entrada inválida:** se rechaza antes de llamar al modelo (`ENTRADA_INVALIDA`), indicando el campo que falló.
- **Salida inválida:** se registra qué campo falló, se le devuelve el error al modelo y se reintenta **una vez**. Si vuelve a fallar, devuelve `SALIDA_INVALIDA` con la lista de errores.
- **Errores de la API:** límite de uso (`LIMITE_DE_USO`), sin conexión (`SIN_CONEXION`), errores HTTP (`HTTP_401`, etc.). Siempre como error estructurado, nunca un traceback.

Para provocar un error de validación a propósito:
```powershell
python src/motor.py "Quiero saber el precio del pase libre" --prompt src/prompts/prompt_malo.txt
```
