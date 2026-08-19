# AstroBlur

Plan tecnico para un MVP de restauracion/deconvolucion de astrofotografia lineal mediante Machine Learning. El objetivo es demostrar restauracion espacial controlada sobre imagenes mono FITS float32, sin reutilizar codigo, modelos ni propiedad intelectual propietaria.

## 1. Conclusion de viabilidad

El MVP es tecnicamente viable si se formula como **restauracion supervisada con degradacion sintetica conocida**, no como deconvolucion ciega general. Una PSF Moffat o Gaussiana, ruido Poisson/read noise y seeing moderado son suficientemente acotados para entrenar una red pequena y medir si recupera detalle sin alterar el flujo.

La limitacion principal no es PyTorch ni CUDA: es la diferencia entre las degradaciones simuladas y las opticas reales. Por ello cada experimento debe conservar el `seed`, la PSF, las unidades de la imagen, la normalizacion y los parametros de ruido. La evaluacion se separara en:

- validacion sintetica con ground truth y PSF conocidos;
- validacion real, sin target perfecto, usando consistencia de flujo, estrellas aisladas, background y revision de artefactos.

El residual U-Net es una buena primera eleccion. La identidad `prediction = input + residual` favorece cambios pequenos y hace visible cuando la red intenta inventar estructura. No se incorporaran GAN, diffusion ni transformers en el MVP.

## 2. Definicion del MVP

### Incluido

- Imagen mono lineal en FITS, float32, con preservacion de header relevante.
- Patches de 256x256; 512x512 como experimento posterior si la memoria GPU lo permite.
- PSF espacialmente constante, Moffat o Gaussiana, con FWHM, beta, elipticidad y rotacion.
- Seeing/desenfoque moderado y ruido Poisson mas read noise Gaussiano.
- Residual U-Net pequena, inferencia tiled con overlap y blending.
- Loss de intensidad, gradiente, frecuencia y flujo estelar.
- Metricas de FWHM, flujo, background, PSNR, SSIM y ringing.
- Exportacion preparada, pero no necesaria para declarar exitoso el MVP, mediante ONNX.

### Fuera de alcance

PSF variable avanzada, coma, astigmatismo severo, aberracion cromatica, tilt, guiado severo, drizzle, integracion PixInsight, TensorRT, RGB y deconvolucion ciega automatica.

## 3. Riesgos y mitigaciones

| Riesgo | Consecuencia | Mitigacion en el MVP |
|---|---|---|
| Simulacion demasiado limpia | Buen resultado sintetico, fallo en datos reales | Mezclar datos reales de alta calidad, variar parametros dentro de rangos medidos y reservar telescopios/campos completos para test |
| Normalizacion incorrecta | Perdida de flujo o saturacion silenciosa | Trabajar sobre imagen lineal, guardar escala y offset, no normalizar por patch de forma independiente |
| Edge effects y tiles | Halos o discontinuidades | Padding reflectivo, contexto de al menos 32 px y ventana de blending |
| Loss perceptual dominante | Estructuras inventadas | No usar loss perceptual; ponderar flujo y baja frecuencia, y monitorizar falsos positivos |
| Deconvolucion no identificable | Varias soluciones visualmente plausibles | Limitar la fuerza de restauracion y evaluar rangos de PSF no vistos |
| Desequilibrio de patches | Red optimizada solo para background | Muestreo estratificado: estrellas, nebulosa/galaxia y background |
| Saturacion o clipping | Targets fisicamente imposibles | Excluir saturados del entrenamiento o conservar una mascara de validez |
| Ruido confundido con detalle | Amplificacion de ruido | Noise-aware channels opcionales, SNR estratificado y metricas de ruido residual |

El umbral de flujo de +/-1% es razonable para estrellas aisladas no saturadas y con una mascara de apertura estable, pero no debe exigirse a estrellas solapadas, saturadas o cercanas al borde. Reportar mediana, percentiles y casos extremos, no solo un promedio.

## 4. Degradacion fisicamente razonable

La simulacion debe operar en cuentas o electrones lineales. Para cada patch se muestrea una configuracion y se registra en un sidecar JSON:

1. Cargar `sharp` y una mascara de validez desde FITS. Retirar o modelar el background antes de convolucionar; volver a anadirlo despues.
2. Generar una PSF centrada, normalizada a suma uno y con tamano impar. Para Moffat:
	 $$P(x,y) = A\left(1 + \frac{r^2}{\alpha^2}\right)^{-\beta}$$
	 donde `alpha` se deriva de FWHM y `beta`; para Gaussiana usar FWHM equivalente.
3. Aplicar elipticidad mediante escalado de ejes y rotacion. Mantener un rango leve y documentado, por ejemplo axial ratio 0.85--1.0; variar la rotacion independientemente.
4. Convolucionar con padding controlado. La PSF debe estar suficientemente recortada para que su masa perdida sea despreciable; comprobar suma y centroide.
5. Convertir a electrones con la ganancia. Aplicar Poisson solo a valores no negativos y despues read noise Gaussiano con sigma en electrones. Volver a unidades de trabajo float32.
6. Anadir fondo suave con gradiente o variacion de baja frecuencia, sin introducir estructura de alta frecuencia. La amplitud debe medirse desde campos reales.
7. Aplicar clipping solo si el instrumento de origen lo requiere y guardar la mascara. El target no debe contener valores imposibles por una saturacion que no estaba en el original.

No se deben combinar al azar parametros incompatibles. Los rangos iniciales se calibraran con catalogos/mediciones de estrellas: FWHM moderado, beta tipico de Moffat, ellipticidad leve, SNR bajo/medio/alto y read noise del instrumento. Las degradaciones se aplicaran on-the-fly o se cachearan con el mismo descriptor para reproducibilidad.

## 5. Dataset y normalizacion

Usar imagenes propias o datos publicos de alta calidad en FITS, lineales y con campos de estrellas, galaxias, nebulosas y background. Separar por imagen completa, no por patch aleatorio: ninguna imagen del mismo campo puede aparecer en train y validation.

Para la red:

- estimar background robusto con mediana o sigma-clipping en una etapa previa;
- mantener una escala global por imagen o por instrumento, almacenada en metadatos;
- usar transformacion monotona opcional para rango dinamico, como `asinh`, solo si se aplica tambien de forma coherente al target y se puede invertir;
- evitar min-max por patch, porque destruye la comparacion de flujo;
- excluir saturacion, bad pixels y bordes mediante mascaras;
- muestrear aproximadamente 40% patches con estrellas, 30% con nebulosidad/galaxia y 30% background, ajustando despues de inspeccionar la distribucion real;
- incluir ejemplos de estrellas aisladas y de blends, pero medirlos por separado.

El split minimo es por campo/instrumento: train 70%, validation 15%, test 15%. El test sintetico debe incluir un rango de parametros retenido y el test real no debe usarse para ajustar rangos.

## 6. Modelo inicial

Entrada: un canal mono. Arquitectura recomendada: U-Net residual con 4 niveles, convoluciones 3x3, canales `32, 64, 128, 256`, activacion SiLU o LeakyReLU, normalizacion ligera (GroupNorm si el batch es pequeno), skip connections y salida de un canal.

```text
residual = network(input, optional_noise_map)
prediction = input + residual
```

La salida puede acotarse con cuidado a un rango fisico valido, pero no conviene usar una activacion que recorte detalles o flujo. Aplicar una mascara de validacion a la loss. En la inferencia, usar tiles solapados, padding reflectivo y blending con ventana Hann/coseno.

La alternativa con ventaja clara es una red que prediga `sharp` y un residual auxiliar, usada solo como ablation: puede ser mas estable si la escala absoluta varia mucho, pero pierde la interpretabilidad de la identidad. Otra alternativa futura es condicionar la red con FWHM, beta y ruido conocidos; no es necesaria para el primer modelo.

## 7. Loss

Sobre valores lineales normalizados globalmente, empezar con:

```text
L = 1.0 * charbonnier
	+ 0.10 * gradient
	+ 0.05 * fft_high_frequency
	+ 0.20 * flux
	+ 0.05 * low_frequency
```

- `charbonnier`: `sqrt((prediction-target)^2 + eps^2)`, robusta frente a outliers.
- `gradient`: L1 de diferencias Sobel o gradientes finitos, con menor peso que pixel.
- `fft_high_frequency`: diferencia L1 de magnitud FFT en bandas radiales, ponderando mas las frecuencias que la PSF atenue pero sin privilegiar el ruido mas alto.
- `flux`: aperturas suaves sobre estrellas del target o catalogo sintetico; penalizar diferencia de suma y, opcionalmente, centroide. No calcular aperturas mediante deteccion dinamica dentro de la loss.
- `low_frequency`: diferencia tras blur gaussiano amplio para proteger fondo y estructuras extensas.

Los pesos son un punto de partida, no una constante universal. Hacer una ablacion de cada termino y ajustar solo con validation. La loss no debe premiar una estrella mas pequena si cambia su suma integrada. En datos con mascara, renormalizar por el numero de pixeles validos.

## 8. Metricas y protocolo

Para cada test registrar por escena, patch y estrella:

- FWHM de estrellas aisladas: ajuste 2D Moffat/Gaussiano y, como respaldo, perfiles de curva de crecimiento. Reportar input, prediction, target y porcentaje respecto al target.
- Flujo: suma en apertura y background local, usando la misma apertura/metodo en target y prediction. Reportar error relativo, mediana y P95.
- PSNR y SSIM, siempre en escala lineal y tambien por regiones de SNR.
- Background: bias de mediana, RMS/MAD, autocorrelacion y cambio de gradiente de baja frecuencia.
- Ringing: energia negativa/positiva en anulos alrededor de estrellas, maxima desviacion radial fuera del nucleo y fraccion de pixeles con oscilacion alternante.
- Estructura: diferencia de baja frecuencia, error de gradiente y detecciones nuevas fuera de la mascara de target/entrada.

El reporte debe incluir tablas y mosaicos visuales con `input`, `prediction`, `target`, residual y mapas de diferencia. Un resultado no se acepta por PSNR alto si falla flujo o ringing.

## 9. Criterios objetivos del MVP

En un test sintetico retenido, por separado para cada clase de patch:

- FWHM de prediction mejora significativamente frente a input y queda mas cerca de target en la mediana;
- flujo de estrellas validas: mediana dentro de +/-1% y P95 dentro de +/-3%;
- no mas del 1% de estrellas validas con error absoluto mayor de 5%;
- ringing no significativamente peor que input y por debajo de un umbral definido con un baseline clasico;
- background bias y RMS dentro de 5% del target o del input, segun la metrica;
- mejora de detalle de alta frecuencia acompanada de mejora frente al target, no solo amplificacion de ruido;
- test en degradaciones no vistas sin colapso del flujo ni artefactos;
- al menos una pequena muestra real no usada en train con estrellas que mantenga las mismas invariantes. La calidad visual se reporta como evidencia, no como unico criterio.

Comparar siempre contra dos baselines: identidad (`prediction=input`) y deconvolucion clasica regularizada (Wiener o Richardson-Lucy con PSF conocida). Si la red no supera ambos en el conjunto adecuado, no se considera demostrada la ventaja del ML.

## 10. Estructura propuesta

```text
astroblur/
├── astroblur/
│   ├── io/fits.py
│   ├── degradation/{psf.py,noise.py,pipeline.py}
│   ├── datasets/{patches.py,splits.py,sampling.py}
│   ├── models/resunet.py
│   ├── losses/{pixel.py,gradient.py,frequency.py,flux.py,composite.py}
│   ├── metrics/{stars.py,quality.py,artifacts.py}
│   ├── inference/tiling.py
│   └── utils/{config.py,reproducibility.py,masking.py}
├── configs/
├── notebooks/
├── tests/
├── train.py
├── evaluate.py
├── inference.py
├── export_onnx.py
├── pyproject.toml
└── README.md
```

Los modulos deben aceptar arrays NumPy y tensores PyTorch en fronteras explicitas. La degradacion NumPy/SciPy tendra una referencia sencilla para tests; la version PyTorch/CUDA se optimizara despues. Registrar config, commit, seed, version de datos y metricas en TensorBoard.

## 11. Plan incremental

### Fase 0: contrato y reproducibilidad

**Objetivo:** fijar formatos, unidades, seeds y estructura minima.

**Archivos:** `pyproject.toml`, `astroblur/io/fits.py`, `astroblur/utils/config.py`, `astroblur/utils/reproducibility.py`, `tests/test_fits.py`.

**Componentes:** lectura float32, escritura FITS, preservacion de header, configuracion YAML/TOML, seeds NumPy/PyTorch/CUDA y logging.

**Tests:** round-trip FITS, dtype, header y reproducibilidad de una configuracion.

**Aceptacion:** el mismo config/seed produce los mismos arrays y metadatos.

### Fase 1: PSF y degradacion de referencia

**Objetivo:** demostrar que el simulador es fisicamente coherente antes de entrenar.

**Archivos:** `degradation/psf.py`, `degradation/noise.py`, `degradation/pipeline.py`, `tests/test_degradation.py`.

**Componentes:** PSF Moffat/Gaussiana, elipticidad/rotacion, convolucion, Poisson/read noise, background y sidecar de parametros.

**Tests:** PSF suma uno, centroide, FWHM esperado, no-negatividad antes de read noise y estadistica de Poisson en muchas muestras.

**Aceptacion:** una estrella delta produce una PSF con parametros medibles y la simulacion no cambia el flujo esperado salvo por ruido.

### Fase 2: dataset y baselines

**Objetivo:** crear pares y establecer una referencia cuantitativa.

**Archivos:** `datasets/patches.py`, `datasets/splits.py`, `datasets/sampling.py`, `evaluate.py`, `metrics/*`, `tests/test_dataset.py`.

**Componentes:** split por campo, muestreo estratificado, mascaras, baseline identidad y Wiener/Richardson-Lucy.

**Tests:** ausencia de leakage, shapes, padding, mascara y balance de clases.

**Aceptacion:** dataset inspeccionable con mosaicos y reporte reproducible de baselines.

### Fase 3: Residual U-Net y loss

**Objetivo:** entrenar el primer modelo controlado.

**Archivos:** `models/resunet.py`, `losses/*`, `train.py`, `configs/baseline.yaml`, `tests/test_model.py`, `tests/test_losses.py`.

**Componentes:** modelo pequena, AMP opcional, checkpointing, TensorBoard, loss compuesta, clipping de gradiente y validacion por epoch.

**Tests:** shape y gradiente, identidad con residual cero, loss cero para target igual a prediction y flujo invariante en una estrella ideal.

**Aceptacion:** overfit de un conjunto diminuto, convergencia estable y mejora sobre identidad sin violar el limite de flujo de validation.

### Fase 4: evaluacion cientifica y generalizacion

**Objetivo:** determinar si el resultado es restauracion y no invencion.

**Archivos:** `metrics/stars.py`, `metrics/artifacts.py`, `evaluate.py`, `notebooks/evaluation.ipynb`, `tests/test_metrics.py`.

**Componentes:** ajuste de estrellas, flujo, ringing, low-frequency, ablations y test no visto/real.

**Tests:** metricas en casos analiticos, estrella desplazada, background plano y ringing conocido.

**Aceptacion:** se cumplen los criterios de la seccion 9 y el reporte conserva ejemplos de fallo.

### Fase 5: inferencia y exportacion

**Objetivo:** empaquetar un flujo de usuario estable.

**Archivos:** `inference.py`, `inference/tiling.py`, `export_onnx.py`, `tests/test_inference.py`.

**Componentes:** tiled inference, blending, FITS output, validacion ONNX y comparacion PyTorch/ONNX.

**Tests:** continuidad entre tiles, conservacion de shape/header y tolerancia numerica ONNX.

**Aceptacion:** una imagen FITS completa se procesa sin seams y ONNX Runtime queda dentro de una tolerancia acordada.

## 12. Secuencia de ejecucion recomendada

1. Implementar y validar una PSF sobre una estrella sintetica.
2. Construir degradacion y verificar flujo estadistico antes de crear el dataset grande.
3. Hacer overfit de pocos patches; esto prueba que el modelo y la loss pueden aprender.
4. Entrenar con identidad y baseline clasico siempre presentes.
5. Activar la loss compuesta y ajustar pesos usando solo validation.
6. Ejecutar metricas automaticas y revision visual de mosaicos.
7. Probar degradaciones fuera de distribucion y una muestra real.
8. Anadir tiled inference y exportacion ONNX solo despues de estabilizar el checkpoint.

## 13. Evolucion posterior

La siguiente extension con mejor relacion valor/riesgo es estimar o introducir como condicion la PSF local. Despues pueden anadirse PSF espacialmente variable, RGB con canales y ruido por banda, aberraciones opticas parametrizadas, entrenamiento con datos reales y un ejecutable ONNX. La integracion C++/PCL debe esperar a que el contrato de inferencia, las metricas y la reproduccion esten congelados.

El proyecto debe mantener una politica de procedencia: registrar origen y licencia de cada FITS, codigo propio, configuraciones y checkpoints entrenados desde cero. No se usaran pesos, datasets ni implementaciones propietarias de herramientas comerciales.

## 14. Estado de implementacion

La primera iteracion ejecutable incluye:

- `astroblur/degradation/psf.py`: PSF Gaussiana y Moffat elipticas, rotables y normalizadas a flujo unitario.
- `astroblur/degradation/pipeline.py`: convolucion, background, conversion ADU/electron, ruido Poisson y read noise.
- `astroblur/io/fits.py`: lectura/escritura FITS mono float32 con validacion de forma y finitud.
- `astroblur/utils/reproducibility.py`: seeds para Python y NumPy.
- `astroblur/datasets/patches.py`: patches on-the-fly reproducibles, sin normalizacion independiente por patch.
- `astroblur/datasets/splits.py`: particion reproducible por campo completo para evitar leakage.
- `astroblur/datasets/sampling.py`: clasificacion heuristica de patches y muestreo estratificado opcional.
- `astroblur/models/resunet.py`: Residual U-Net pequena para entrada mono y patches de tamano par.
- `astroblur/losses/`: Charbonnier, gradiente, FFT de altas frecuencias, flujo y loss compuesta.
- `astroblur/baselines/`: identidad, Wiener estabilizado y Richardson-Lucy con PSF conocida.
- `astroblur/metrics/`: flujo, centroide, FWHM radial, ringing negativo, PSNR, SSIM y background robusto.
- `train.py`: entrenamiento reproducible con FITS, validacion, AMP en CUDA compatible y checkpoints.
- `evaluate.py`: reporte JSON reproducible comparando baselines y, opcionalmente, un checkpoint U-Net.
- `astroblur/inference/tiling.py` e `inference.py`: inferencia tiled con overlap, blending y salida FITS.
- `tests/`: pruebas de PSF, flujo, reproducibilidad y FITS.

Para preparar un entorno local con Python 3.12+:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pytest
```

Ejemplo de inferencia sobre una imagen completa:

```bash
.venv/bin/python inference.py --input input.fits --checkpoint checkpoints/resunet.pt \
	--output restored.fits --tile-size 256 --overlap 32 --overwrite
```

El siguiente bloque de implementacion es preparar un runner de experimentos sobre varios FITS y ampliar la evaluacion a campos reales. La separacion por campo y el muestreo estratificado ya estan disponibles; el clasificador de patches es un heuristico de muestreo y no sustituye catalogos o mascaras estelares para metricas finales.
