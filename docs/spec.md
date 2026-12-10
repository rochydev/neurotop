# neurotop — un htop para las neuronas de un LLM

> Spec del proyecto (en español).

## Qué quiero construir

`neurotop` es una aplicación de terminal escrita en Rust que carga un modelo de lenguaje pequeño en local y, mientras genera texto, muestra en tiempo real qué está pasando dentro: qué capas se activan, qué neuronas se encienden, a qué tokens anteriores atiende cada cabeza de atención, qué token "predeciría" cada capa (logit lens) y entre qué candidatos duda el modelo antes de elegir.

El objetivo es doble:

1. Que entre por los ojos. Tiene que ser bonito y fluido, pensado para grabar demos de 20 segundos para redes y para el README. Un vídeo del modelo "pensando" debe entenderse sin explicar nada.
2. Que sea técnicamente serio. Código limpio, bien estructurado y testeado, publicable como open source en GitHub (usuario RochyDev) sin vergüenza.

Trabajo en Windows (PC con RTX 5080) y también quiero que funcione en Linux y macOS.

## Stack

* Inferencia: `candle-core`, `candle-nn`, `candle-transformers` (Hugging Face). `tokenizers` y `hf-hub` para descargar modelo y tokenizer.
* TUI: `ratatui` + `crossterm`.
* CLI: `clap` (derive).
* Errores: `thiserror` en las librerías y `anyhow` solo en el binario.
* Logging: `tracing` + `tracing-subscriber` escribiendo a fichero (nunca a stdout, que rompería la TUI). Nivel configurable con `RUST_LOG`.
* Serialización de trazas: `serde`, con un formato binario compacto (p. ej. `postcard` o `bincode`) y export opcional a JSON.
* Concurrencia: hilo dedicado para inferencia y comunicación por canales (`crossbeam-channel` o `std::sync::mpsc`). No hace falta async salvo que lo justifiques.
* GPU: CPU por defecto. CUDA y Metal como features opcionales (`--features cuda` / `metal`). Ojo: la RTX 5080 es Blackwell (sm_120) y necesita un CUDA Toolkit reciente; si candle/cudarc da guerra, que no bloquee el proyecto. La CPU tiene que ir bien con modelos de 135M–500M.

## Modelo

* Empezamos con una sola familia de arquitectura: Llama (sirve para SmolLM2, TinyLlama y Llama 3.2).
* Modelo por defecto: SmolLM2-360M-Instruct en safetensors. Que también funcione con SmolLM2-135M (rápido para desarrollar) y, si da tiempo, con Llama-3.2-1B.
* Nada de GGUF/cuantizados en el MVP. Se puede añadir más adelante.

## El problema técnico clave

Las implementaciones de `candle-transformers` no exponen los estados intermedios (residual stream por capa, activaciones del MLP, pesos de atención). Por eso:

1. Vendoriza la implementación Llama de `candle-transformers` dentro de nuestro crate `engine`, con atribución y licencia en la cabecera del fichero.
2. Añádele un mecanismo de sondas (probes): un trait tipo `Probe` (o un struct `Recorder` que se pasa por `&mut` al forward) que recibe en cada capa:
   * residual stream antes y después de la capa,
   * activaciones del MLP (salida de la activación SwiGLU, antes de `down_proj`),
   * pesos de atención (post-softmax) de cada cabeza solo para la posición del token actual.
3. Cuando no hay sonda activa, el coste extra tiene que ser cero o casi cero.
4. Test de corrección obligatorio: para el mismo prompt, los logits de nuestro modelo vendorizado deben coincidir (con tolerancia) con los de `candle-transformers` sin modificar. Es el test más importante del proyecto.

## Reducción de datos (en el hilo de inferencia, no en la UI)

Nunca mandes tensores enteros a la UI. Por cada token generado, el engine calcula un `TokenFrame` (serializable) con:

* token elegido, texto decodificado, posición;
* top-k candidatos (k≈10) con probabilidad, y la entropía de la distribución;
* por capa:
   * norma del residual stream y cuánto ha cambiado respecto a la capa anterior;
   * activación del MLP agrupada en N buckets (p. ej. 64 u 128, con max o mean-abs por bucket) para el heatmap, más las top-n neuronas individuales (índice + valor);
   * por cabeza de atención: entropía y top-3 posiciones a las que atiende;
   * logit lens: aplicar `final_norm` + `lm_head` al residual de esa capa y quedarse con el top-3 de tokens y su probabilidad. Ojo con el coste (vocab × hidden × nº de capas por token). Hazlo activable y mide cuánto cuesta.
* tiempos: ms del forward y tokens/s.

Una sesión entera es un `Trace` = metadatos (modelo, prompt, parámetros de sampling, versión del formato) + `Vec<TokenFrame>`. Versiona el formato desde el principio.

## Arquitectura

Workspace de Cargo:

```
neurotop/
├── Cargo.toml              # workspace, lints compartidos, profile.release optimizado
├── crates/
│   ├── trace/              # tipos de datos puros (TokenFrame, Trace…), serde, sin dependencias pesadas
│   ├── engine/             # carga del modelo, Llama vendorizado + probes, sampling, reducción → TokenFrame
│   ├── tui/                # app ratatui: estado, eventos, widgets, temas. NO depende de candle
│   └── cli/                # binario `neurotop`: clap, wiring, logging
├── traces/demo.ntrace      # traza de ejemplo incluida para el modo demo
└── README.md
```

Reglas:

* `tui` solo depende de `trace`, no de `engine`. Así la UI se desarrolla y se testea reproduciendo trazas grabadas, sin cargar ningún modelo.
* `engine` no sabe nada de la UI.
* La TUI sigue una arquitectura tipo Elm/TEA: `App` (estado) → `Action` (enum) → `update()` → `view()`. Nada de lógica de negocio dentro del render.
* Bucle de UI desacoplado de la inferencia: la UI se redibuja a ~30–60 fps aunque el modelo vaya a 5 tokens/s. Las animaciones (transiciones de color en el heatmap) se interpolan en la UI.
* Historial en memoria: todos los frames de la sesión, para poder navegar hacia atrás.

## CLI

```
neurotop run   [--model <hf-id|ruta>] [--prompt "..."] [--temp 0.7] [--top-p 0.9] [--seed N] [--max-tokens N] [--record out.ntrace] [--no-logit-lens] [--device cpu|cuda|metal]
neurotop replay <fichero.ntrace> [--speed 1.0]
neurotop demo                 # reproduce la traza incluida: cero setup, ideal para quien llega desde GitHub
neurotop export <fichero.ntrace> --json out.json
```

Si no se pasa `--prompt`, la app arranca con una caja de texto para escribirlo.

## Interfaz (lo que tiene que lucir)

Layout por defecto (adaptable al tamaño de la terminal y con un layout compacto cuando sea pequeña):

```
┌ neurotop ─ SmolLM2-360M ─ cpu ─ 14.2 tok/s ─ token 37/128 ──────────── [LIVE ●] ┐
│ ┌ Output ──────────────────────────────┐ ┌ Next token ─────────────────────────┐ │
│ │ The capital of France is Paris, and  │ │ ▸ the      ███████████████▏ 0.62    │ │
│ │ its most famous landmark is the▌     │ │   its      █████▌           0.21    │ │
│ │ (cada token coloreado por confianza; │ │   a        ██▏              0.07    │ │
│ │  el seleccionado, subrayado)         │ │   entropy 1.21 bits                 │ │
│ └──────────────────────────────────────┘ └─────────────────────────────────────┘ │
│ ┌ Layers × neurons (MLP) ─────────────────────────────┐ ┌ Logit lens ──────────┐ │
│ │ L00 ▀▀▀▄▄▀▀▀▀▄▄▄▀▀▀▀▀▀▄▄▀▀▀▀▀▀▀▀▀▄▄▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀ │ │ L00  ,     .     and │ │
│ │ ...  heatmap con half-blocks (▀) = doble resolución │ │ ...                  │ │
│ │ L31 ▀▀▀▀▀▀▀▀▄▄▄▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀ │ │ L31  the   its   a   │ │
│ └─────────────────────────────────────────────────────┘ └──────────────────────┘ │
│ ┌ Attention · layer 18 ─────────────────────────────────────────────────────────┐ │
│ │ grid de cabezas: cada celda muestra a qué tokens previos mira esa cabeza       │ │
│ └───────────────────────────────────────────────────────────────────────────────┘ │
│ ◀━━━━━━━━━━━━━━━━━━━━━━━━━━━━━●━━━━━━━━━━━━━━━━━━━━━▶  timeline                   │
│ space pause · ←/→ token · ↑/↓ layer · tab panel · v view · ? help · q quit        │
└───────────────────────────────────────────────────────────────────────────────────┘
```

Paneles:

1. Output: el texto generado en streaming. Cada token se colorea según la confianza (probabilidad o entropía) y se puede seleccionar con ←/→ para "viajar" a ese momento. Todos los demás paneles muestran el estado de ese token.
2. Next token: barras con los top-k candidatos, el elegido marcado y la entropía.
3. Layers × neurons: heatmap con capas en filas y buckets de neuronas en columnas. Usa caracteres half-block para tener el doble de resolución vertical. Destaca la capa seleccionada. Al pulsar Enter en una capa se abre un detalle con las top neuronas individuales.
4. Logit lens: para cada capa, el top-1/top-3 de tokens que predeciría. Tiene que verse cómo la predicción "cristaliza" en las capas finales: resalta la primera capa en la que aparece el token finalmente elegido.
5. Attention: para la capa seleccionada, un grid de cabezas. Cada una muestra a qué tokens anteriores mira (los tokens del prompt con intensidad de color).
6. Timeline: barra para navegar por los tokens de la sesión, con un sparkline de entropía por token encima (así se ven los momentos de duda).
7. Status bar: modelo, dispositivo, tok/s, modo (LIVE / PAUSED / REPLAY / STEP) y un indicador de grabación.

Modos:

* Live: genera de forma continua.
* Step: genera un token por cada pulsación de `n`. Es ideal para explicar.
* Replay: reproduce un `.ntrace` con velocidad ajustable.

Detalles visuales:

* Colormaps perceptuales (viridis, magma, inferno) en truecolor, con fallback automático a 256 colores si la terminal no soporta truecolor. Cambio de tema con `c`.
* Transiciones suaves en el heatmap (interpola entre frames, nada de parpadeos).
* Bordes redondeados, títulos discretos y una paleta coherente. Nada de arcoíris aleatorio.
* `?` abre un overlay de ayuda con todos los atajos y una línea que explique cada panel en lenguaje sencillo (para quien no sabe qué es un logit lens).
* Arranque: mientras carga/descarga el modelo, pantalla de carga con barra de progreso, no una terminal congelada.
* Errores (modelo no encontrado, sin red…) mostrados dentro de la TUI de forma legible, y la terminal siempre restaurada al salir, también con panic (panic hook que restaure crossterm).

## Calidad

* `rustfmt` y `clippy` limpios con `-D warnings`. Lints del workspace en `[workspace.lints]` (incluye `clippy::pedantic` con las excepciones razonables documentadas).
* Sin `unwrap()`/`expect()` fuera de tests salvo invariantes justificados con comentario.
* Tests:
   * corrección del modelo vendorizado vs upstream (ver arriba);
   * unit tests de las reducciones (bucketing, entropía, top-k, logit lens), que son funciones puras;
   * roundtrip de serialización de `Trace` y test de compatibilidad de versión;
   * snapshot tests de la UI con `ratatui::backend::TestBackend` + `insta`, renderizando la traza demo a varios tamaños de terminal;
   * los tests que necesitan descargar un modelo marcados con `#[ignore]` o detrás de una feature, para que `cargo test` sea rápido y offline.
* CI con GitHub Actions: fmt, clippy y tests en Linux, Windows y macOS.
* `profile.release` con `lto = "thin"`, `codegen-units = 1`. El perfil dev con `opt-level` alto para las dependencias (si no, candle en debug es inusable).
* Benchmark simple (aunque sea un comando `--bench-run`) que reporte tok/s con y sin probes y con y sin logit lens.

## README

En inglés, con:

* GIF/vídeo de demo arriba del todo (genera el script de grabación con [VHS](https://github.com/charmbracelet/vhs) para que se pueda regenerar);
* qué es y por qué mola, en 3 líneas;
* instalación (`cargo install`, más binarios en Releases si da tiempo);
* `neurotop demo` como primer comando;
* explicación breve de cada panel (qué es el residual stream, el logit lens, la atención) para quien no sabe de interpretabilidad;
* arquitectura en un diagrama sencillo;
* licencia MIT OR Apache-2.0 y atribución a candle por el código vendorizado.

## Hitos

1. M0 – Esqueleto: workspace, crates vacíos, lints, CI y `neurotop --help`.
2. M1 – Engine sin UI: carga SmolLM2-135M/360M y genera texto por stdout con sampling configurable. Llama vendorizado + test de corrección vs upstream pasando.
3. M2 – Probes y trazas: sondas, reducción a `TokenFrame`, `--record` a `.ntrace`, `export --json` y benchmark con/sin probes.
4. M3 – TUI en replay: toda la interfaz funcionando sobre una traza grabada (sin modelo), con snapshot tests. Aquí es donde más hay que cuidar el diseño.
5. M4 – Live y step: hilo de inferencia conectado a la TUI, modos live/step, pantalla de carga y manejo de errores.
6. M5 – Logit lens y atención: paneles completos, coste medido y optimizado.
7. M6 – Pulido: temas, fallback de color, ayuda, layout compacto, README, script VHS, traza demo incluida y primera release.
