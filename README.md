# Realtime Translate Bridge

Aplicacion local para traducir voz en tiempo real y reenviarla como audio sintetizado hacia un dispositivo virtual de salida. Esta pensada para reuniones, demos o llamadas donde una persona habla por su microfono fisico y otra aplicacion recibe la traduccion como si fuera un microfono nuevo.

## Descripcion corta

Realtime Translate Bridge captura voz desde un microfono, la traduce en vivo, genera una nueva voz sintetizada con TTS configurable y la redirige hacia un dispositivo virtual para usarla como entrada en videollamadas u otras aplicaciones.

## Que hace

- Captura audio desde un microfono local.
- Lo envia al endpoint de traduccion realtime de OpenAI.
- Muestra en pantalla la transcripcion traducida.
- Toma esa transcripcion traducida y genera audio nuevo con TTS de OpenAI.
- Permite elegir la voz del TTS desde la interfaz.
- Reproduce el audio sintetizado hacia un dispositivo de salida, por ejemplo un cable virtual.
- Guarda un WAV opcional con el audio final despues del buffer de reproduccion, es decir, una referencia muy cercana a lo que sale al dispositivo virtual.

## Flujo interno

```text
Microfono fisico
  -> captura PCM 24 kHz
  -> Realtime Translation
  -> transcript traducido
  -> segmentacion por frases
  -> cola TTS
  -> generacion de audio sintetizado
  -> remuestreo al sample rate de salida
  -> jitter buffer de reproduccion
  -> dispositivo de salida virtual
  -> WAV final post-buffer
```

## Arquitectura

### Backend

- `server.py`
  - Expone la API HTTP y WebSocket.
  - Sirve la interfaz web.
  - Publica dispositivos de entrada/salida y lenguajes.
  - Arranca y detiene sesiones de traduccion.
  - Emite metricas de la sesion al navegador.

- `translator.py`
  - Captura audio del microfono con `sounddevice`.
  - Mantiene la conexion WebSocket con Realtime Translation.
  - Recibe transcript traducido.
  - Segmenta el texto y lo manda al endpoint de speech/TTS.
  - Convierte PCM, remuestrea con `scipy`, administra el buffer de playback y guarda el WAV final.
  - Hace cierre graceful para no cortar la ultima frase al presionar `Stop`.

### Frontend

- `static/index.html`
  - Dashboard en una sola pagina.
  - Selector de dispositivos, idioma, voz TTS y sample rate.
  - Transcript visible en vivo.
  - Panel de metricas del pipeline.

## Herramientas usadas

- Python 3
- FastAPI
- Uvicorn
- WebSockets
- `sounddevice`
- `numpy`
- `scipy`
- `python-dotenv`
- OpenAI Realtime Translation
- OpenAI Text-to-Speech
- HTML/CSS/JavaScript sin framework

## Requisitos

1. Python instalado.
2. Un dispositivo de entrada de audio funcional.
3. Una clave de API de OpenAI.
4. Opcional, pero recomendado para llamadas: un cable virtual de audio.

## Configuracion del entorno

1. Crear un archivo `.env` a partir de `.env.example`.
2. Completar la clave:

```env
OPENAI_API_KEY=your_openai_api_key_here
```

## Dependencias

Instalar las librerias necesarias:

```powershell
pip install fastapi uvicorn sounddevice websocket-client scipy numpy python-dotenv
```

## Ejecutar la app

Desde la carpeta del proyecto:

```powershell
python server.py
```

Luego abrir:

```text
http://127.0.0.1:7860
```

## Uso basico

1. Elegir el microfono fisico en `Input`.
2. Elegir el dispositivo de salida.
3. Elegir el idioma destino.
4. Elegir la voz TTS.
5. Seleccionar el sample rate de salida.
6. Marcar o desmarcar `Save WAV recording`.
7. Presionar `Start Translation`.
8. Hablar normalmente.
9. Presionar `Stop` al terminar.

La app espera a drenar texto pendiente, cola TTS y buffer de audio antes de cerrar, para reducir el riesgo de cortar la ultima frase.

## Como redireccionar el audio a un microfono virtual

En Windows, una forma comun es usar un cable virtual de audio como VB-CABLE.

### Configuracion esperada

- En esta app:
  - `Output`: `CABLE Input (VB-Audio Virtual Cable)`

- En la aplicacion destino:
  - Zoom, Teams, Meet, Discord u otra app
  - `Microphone`: `CABLE Output (VB-Audio Virtual Cable)`

### Que significa eso

El audio traducido sale de esta aplicacion hacia `CABLE Input`.
El cable virtual lo expone del otro lado como `CABLE Output`.
La aplicacion de videollamada toma `CABLE Output` como si fuera un microfono real.

```text
App de traduccion
  -> CABLE Input
  -> cable virtual
  -> CABLE Output
  -> Zoom / Teams / Meet como microfono
```

## Archivo WAV

Si `Save WAV recording` esta activado, se genera:

```text
translated_output.wav
```

Ese archivo se guarda despues del buffer de reproduccion, con el sample rate de salida configurado. Sirve para comparar lo escuchado por la otra persona contra el audio final producido por la app.

## Metricas visibles

Las metricas actuales reflejan el pipeline nuevo basado en transcript traducido y TTS:

- `Runtime`
- `First Transcript`
- `First TTS Audio`
- `First Playback`
- `Latest Segment E2E`
- `Average Segment E2E`
- `Average TTS Request`
- `Average Queue Wait`
- `Last Queue Wait`
- `Last TTS Request`
- `Playback Writes`
- `Playback Buffer`
- `Start Delay`
- `Underruns`
- `Last Starve`
- `TTS Pending`
- `TTS Done`
- `Audio Chunks`
- `Audio Output`

Estas metricas ayudan a distinguir:

- demora inicial de traduccion,
- espera de segmentacion,
- cola TTS,
- tiempo de generacion de voz,
- comportamiento del buffer de salida,
- y posibles vacios de reproduccion.

## Notas operativas

- Si el audio final suena natural pero con mas latencia, suele deberse al tiempo necesario para traducir, segmentar y sintetizar por TTS.
- Si `Underruns` crece mucho y el audio se corta, el buffer o el ritmo de generacion TTS pueden necesitar ajuste.
- Si la voz elegida no convence, se puede cambiar desde el selector `TTS voice`.
- Al detener una sesion, el cierre es graceful y puede tardar unos segundos si aun queda audio por emitir.
- The synthesized voice is AI-generated.

## Estructura del proyecto

```text
.
|-- server.py
|-- translator.py
|-- static/
|   `-- index.html
|-- .env.example
`-- README.md
```
