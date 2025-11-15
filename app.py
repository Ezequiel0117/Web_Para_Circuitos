import cv2
import serial
import time
import numpy as np
from flask import Flask, render_template, Response, jsonify
from ultralytics import YOLO

app = Flask(__name__)

# --- Configuración Global ---
PUERTO_ARDUINO = 'COM3' 
BAUD_RATE = 9600
MODELO_YOLO = 'best.pt'
tiempo_ultimo_comando = 0
COOLDOWN_COMANDO = 3.0

# --- Constantes de Filtrado AJUSTADAS ---
CONFIDENCE_THRESHOLD = 0.5   # Igual que en Django para permitir detecciones
MAX_BOX_AREA_RATIO = 0.3     # Para ignorar objetos muy cercanos/grandes, igual que en Django
MIN_BOX_AREA_RATIO = 0.005   # Bajado para permitir objetos más lejanos sin misclasificar demasiado; ajusta si necesitas ignorar más lejanos

# --- Sistema de confirmación ---
FRAMES_PARA_CONFIRMAR = 1    # Mantenido en 1 para procesamiento por frame
detecciones_consecutivas = {'clase': 'N', 'count': 0}
ultimo_comando_enviado = 'N'
tiempo_ultimo_comando = 0
COOLDOWN_COMANDO = 3.0

# Inicialización de variables seriales y del modelo
arduino = None
model = None

# --- Inicialización del Modelo YOLO ---
try:
    model = YOLO(MODELO_YOLO)
    print(f"✓ Modelo YOLO '{MODELO_YOLO}' cargado exitosamente.")
except Exception as e:
    print(f"✗ ERROR: No se pudo cargar el modelo YOLO.")
    print(f"  Detalle: {e}")

# --- Inicialización de la Conexión Serial ---
try:
    arduino = serial.Serial(PUERTO_ARDUINO, BAUD_RATE, timeout=1)
    time.sleep(2)
    print(f"✓ Conexión Serial establecida en {PUERTO_ARDUINO}.")
    CONEXION_SERIAL_OK = True
except serial.SerialException as e:
    print("-" * 60)
    print(f"⚠ ADVERTENCIA: No se conectó con Arduino en {PUERTO_ARDUINO}.")
    print("  El servidor web funcionará en modo SIMULACIÓN.")
    print(f"  Detalle: {e}")
    print("-" * 60)
    CONEXION_SERIAL_OK = False


def enviar_comando_arduino(clase):
    """
    Envía el comando al Arduino SOLO si:
    1. Se detectó en el número requerido de frames consecutivos
    2. Ha pasado el tiempo de cooldown
    """
    global ultimo_comando_enviado, tiempo_ultimo_comando, detecciones_consecutivas
    
    comandos_validos = ['P', 'V', 'C', 'M']  # Agregado 'M' para metal
    
    # Actualizar contador de detecciones consecutivas
    if clase in comandos_validos:
        if detecciones_consecutivas['clase'] == clase:
            detecciones_consecutivas['count'] += 1
        else:
            # Nueva clase detectada, reiniciar contador
            detecciones_consecutivas = {'clase': clase, 'count': 1}
    else:
        # No hay detección válida, reiniciar
        detecciones_consecutivas = {'clase': 'N', 'count': 0}
        return
    
    # Solo enviar si se confirma en el número de frames
    if detecciones_consecutivas['count'] < FRAMES_PARA_CONFIRMAR:
        return
    
    # Verificar cooldown
    tiempo_actual = time.time()
    if clase == ultimo_comando_enviado:
        if tiempo_actual - tiempo_ultimo_comando < COOLDOWN_COMANDO:
            return  # Aún en cooldown
    
    # Enviar comando
    if CONEXION_SERIAL_OK and arduino:
        try:
            comando = clase.encode('utf-8')
            arduino.write(comando)
            print(f"✓ Comando '{clase}' → Arduino (confirmado en {detecciones_consecutivas['count']} frames)")
            ultimo_comando_enviado = clase
            tiempo_ultimo_comando = tiempo_actual
            detecciones_consecutivas = {'clase': 'N', 'count': 0}
        except Exception as e:
            print(f"✗ Error al enviar comando: {e}")
    elif not CONEXION_SERIAL_OK:
        print(f"⚠ Simulación: Comando '{clase}' confirmado (Arduino desconectado)")
        ultimo_comando_enviado = clase
        tiempo_ultimo_comando = tiempo_actual
        detecciones_consecutivas = {'clase': 'N', 'count': 0}


def clasificar_con_ia(frame):
    """
    Procesa el frame con YOLO aplicando FILTROS ANTES DE DIBUJAR:
    - Solo dibuja bounding boxes para detecciones válidas
    - Confianza >= 0.5
    - Área entre 0.5% y 30%
    """
    if model:
        h, w, _ = frame.shape
        total_area = h * w
        
        results = model(frame, verbose=False)
        r = results[0] 
        
        # Copia del frame original SIN detecciones automáticas
        frame_con_detecciones = frame.copy()
        
        clase_detectada = 'N'
        mejor_confianza = 0
        
        mapeo_comandos = {
            'plastic': 'P',
            'paper': 'C',
            'glass': 'V',
            'metal': 'M'
        }
        
        traducciones = {
            'plastic': 'plastico',
            'paper': 'papel',
            'glass': 'vidrio',
            'metal': 'metal'
        }
        
        # Diccionario para agrupar por clase similar a Django
        residuos_por_clase = {}
        detecciones_rechazadas = []  # Para debug
        
        if r.boxes:
            for box in r.boxes:
                conf = float(box.conf)
                clase_nombre = model.names[int(box.cls)].lower()
                
                # FILTRO 1: Confianza mínima
                if conf < CONFIDENCE_THRESHOLD:
                    detecciones_rechazadas.append(f"{clase_nombre}: Baja confianza ({conf:.0%})")
                    continue

                # Calcular dimensiones del bounding box
                xyxy = box.xyxy[0].tolist()
                x_min, y_min, x_max, y_max = map(int, xyxy)
                
                box_width = x_max - x_min
                box_height = y_max - y_min
                box_area = box_width * box_height
                area_ratio = box_area / total_area

                # FILTRO 2: Área máxima (objetos demasiado cerca)
                if area_ratio > MAX_BOX_AREA_RATIO:
                    detecciones_rechazadas.append(f"{clase_nombre}: Muy cerca ({area_ratio:.1%})")
                    continue

                # FILTRO 3: Área mínima (objetos muy lejanos)
                if area_ratio < MIN_BOX_AREA_RATIO:
                    detecciones_rechazadas.append(f"{clase_nombre}: Muy lejano ({area_ratio:.1%})")
                    continue

                # ✓ Detección VÁLIDA
                if clase_nombre in mapeo_comandos:
                    comando = mapeo_comandos[clase_nombre]
                    residuo = traducciones.get(clase_nombre, clase_nombre)
                    if comando not in residuos_por_clase:
                        residuos_por_clase[comando] = {'confidencias': [], 'boxes': [], 'clase_nombre': residuo}
                    residuos_por_clase[comando]['confidencias'].append(conf)
                    residuos_por_clase[comando]['boxes'].append((x_min, y_min, x_max, y_max))
        
        # Procesar y dibujar SOLO detecciones válidas (similar a Django)
        if residuos_por_clase:
            # Seleccionar la clase con la mejor confianza general
            mejor_clase = max(residuos_por_clase, key=lambda k: max(residuos_por_clase[k]['confidencias']))
            clase_detectada = mejor_clase
            mejor_confianza = max(residuos_por_clase[mejor_clase]['confidencias'])
            
            # Dibujar TODAS las boxes válidas
            for comando, datos in residuos_por_clase.items():
                max_conf = max(datos['confidencias'])
                residuo = datos['clase_nombre']
                for box in datos['boxes']:
                    x_min, y_min, x_max, y_max = box
                    cv2.rectangle(frame_con_detecciones, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
                    cv2.putText(frame_con_detecciones, f"{residuo} ({round(max_conf * 100, 1)}%)",
                                (x_min, y_min - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            
            # Debug
            print(f"✓ Detectado: {clase_detectada} | Conf: {mejor_confianza:.0%}")
        
        # Debug rechazos
        if detecciones_rechazadas and not residuos_por_clase:
            for rechazo in detecciones_rechazadas[:3]:
                print(f"✗ Rechazado: {rechazo}")
        
        # Mostrar info en pantalla
        color_texto = (0, 255, 0) if clase_detectada != 'N' else (100, 100, 100)
        cv2.putText(frame_con_detecciones, f"Comando: {clase_detectada}", 
                    (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, color_texto, 3)
        
        if clase_detectada != 'N':
            info_texto = f"Conf: {mejor_confianza:.0%} | Confirmando: {detecciones_consecutivas['count']}/{FRAMES_PARA_CONFIRMAR}"
            cv2.putText(frame_con_detecciones, info_texto,
                        (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        else:
            cv2.putText(frame_con_detecciones, "Esperando objeto valido...",
                        (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 150, 150), 2)

        return clase_detectada, frame_con_detecciones
    
    else:
        cv2.putText(frame, "ERROR: IA no disponible", 
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        return 'N', frame


def generar_frames():
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("✗ ERROR: No se puede acceder a la cámara.")
        frame_error = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(frame_error, "CAMARA NO DISPONIBLE", 
                    (100, 240), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        ret, buffer = cv2.imencode('.jpg', frame_error)
        yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
        return

    print("✓ Cámara iniciada. Esperando detecciones...")

    while True:
        success, frame = cap.read()
        if not success:
            break
        
        # 1. Ejecutar IA
        clase_detectada, frame_output = clasificar_con_ia(frame)
        
        # 2. Enviar comando
        enviar_comando_arduino(clase_detectada)
        
        # 3. Stream
        ret, buffer = cv2.imencode('.jpg', frame_output)
        frame_bytes = buffer.tobytes()
        
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        
        time.sleep(0.05)

    cap.release()


@app.route('/')
def index():
    estado_serial = "OK" if CONEXION_SERIAL_OK else f"ERROR: No se pudo conectar a {PUERTO_ARDUINO}"
    estado_ia = "Cargado" if model else "ERROR: No disponible"
    return render_template('index.html', estado_serial=estado_serial, estado_ia=estado_ia)


@app.route('/video_feed')
def video_feed():
    return Response(generar_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


if __name__ == '__main__':
    print("\n" + "="*60)
    print("🚀 SERVIDOR INICIADO")
    print("="*60)
    print(f"📊 Filtros ajustados:")
    print(f"   • Confianza mínima: {CONFIDENCE_THRESHOLD:.0%}")
    print(f"   • Área válida: {MIN_BOX_AREA_RATIO:.1%} - {MAX_BOX_AREA_RATIO:.0%}")
    print(f"   • Frames para confirmar: {FRAMES_PARA_CONFIRMAR}")
    print(f"   • Cooldown: {COOLDOWN_COMANDO}s")
    print("="*60 + "\n")
    
    app.run(host='127.0.0.1', port=5000, debug=True, threaded=True)