# sistema_monitoreo_temperatura_mejorado.py
import numpy as np
import matplotlib.pyplot as plt
import cv2
import pandas as pd
import time
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

class SistemaMonitoreoTemperatura:
    def __init__(self):
        self.temperaturas = []
        self.tiempos = []
        self.alertas = []
        self.limite_temperatura = 25.0
        self.simulacion_activa = False
        self.visualizacion_activa = False
        
    def simular_sensor_temperatura(self, horas=24):
        """Simula datos de temperatura para un almacén"""
        print("🔍 Iniciando simulación de sensor de temperatura...")
        self.simulacion_activa = True
        
        # Limpiar datos anteriores
        self.temperaturas = []
        self.tiempos = []
        self.alertas = []
        
        # Simulación con tendencia más realista
        np.random.seed(42)
        base_temp = 18
        variacion_diurna = 8 * np.sin(np.linspace(0, 2*np.pi, horas))
        ruido = np.random.normal(0, 1.5, horas)
        
        temperaturas_simuladas = base_temp + variacion_diurna + ruido
        
        for i, temp in enumerate(temperaturas_simuladas):
            self.temperaturas.append(temp)
            self.tiempos.append(i)
            
            # Detectar alertas
            if temp > self.limite_temperatura:
                alerta = {
                    'tiempo': i,
                    'temperatura': temp,
                    'mensaje': f'ALERTA: Temperatura crítica {temp:.1f}°C',
                    'nivel': 'ALTO',
                    'timestamp': datetime.now().strftime("%H:%M:%S")
                }
                self.alertas.append(alerta)
                print(f"🚨 {alerta['mensaje']}")
            elif temp > self.limite_temperatura - 2:
                print(f"⚠️  Advertencia: Temperatura elevada {temp:.1f}°C")
            else:
                print(f"✅ Temperatura normal: {temp:.1f}°C")
                
            time.sleep(0.1)  # Simular tiempo real
            
        self.simulacion_activa = False
        return temperaturas_simuladas
    
    def visualizar_datos_opencv(self):
        """Visualización en tiempo real usando OpenCV con interfaz mejorada"""
        print("🎨 Iniciando visualización con OpenCV...")
        print("💡 Presiona 'q' para salir, 'p' para pausar, 'r' para reanudar")
        
        self.visualizacion_activa = True
        pausa = False
        
        # Crear ventana
        cv2.namedWindow('Monitoreo de Temperatura - Almacén', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('Monitoreo de Temperatura - Almacén', 800, 600)
        
        while self.visualizacion_activa:
            if not self.temperaturas:
                print("❌ No hay datos de temperatura para visualizar")
                break
                
            for i, temp in enumerate(self.temperaturas):
                if not self.visualizacion_activa:
                    break
                    
                while pausa:
                    key = cv2.waitKey(100) & 0xFF
                    if key == ord('r'):  # Reanudar
                        pausa = False
                        print("▶️ Visualización reanudada")
                    elif key == ord('q'):  # Salir
                        self.visualizacion_activa = False
                        break
                    if not self.visualizacion_activa:
                        break
                
                if not self.visualizacion_activa:
                    break
                
                # Crear imagen con fondo profesional
                img = np.ones((600, 800, 3), dtype=np.uint8) * 240  # Fondo gris claro
                
                # Cabecera
                cv2.rectangle(img, (0, 0), (800, 80), (30, 30, 60), -1)
                cv2.putText(img, 'SISTEMA DE MONITOREO DE TEMPERATURA - ALMACÉN', 
                           (40, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                cv2.putText(img, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), 
                           (550, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
                
                # Configurar colores según temperatura
                if temp > self.limite_temperatura:
                    color = (0, 0, 255)  # Rojo
                    estado = "CRÍTICO"
                    color_fondo = (0, 0, 100)
                elif temp > self.limite_temperatura - 2:
                    color = (0, 165, 255)  # Naranja
                    estado = "ALERTA"
                    color_fondo = (0, 80, 160)
                else:
                    color = (0, 128, 0)  # Verde
                    estado = "NORMAL"
                    color_fondo = (0, 80, 0)
                
                # Panel de temperatura actual
                cv2.rectangle(img, (50, 100), (750, 180), color_fondo, -1)
                cv2.rectangle(img, (50, 100), (750, 180), color, 2)
                
                cv2.putText(img, f'TEMPERATURA ACTUAL: {temp:.1f}°C', 
                           (70, 140), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
                cv2.putText(img, f'ESTADO: {estado}', 
                           (70, 170), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 1)
                
                # Panel de información
                cv2.rectangle(img, (50, 200), (350, 280), (200, 200, 200), -1)
                cv2.rectangle(img, (50, 200), (350, 280), (100, 100, 100), 1)
                
                cv2.putText(img, f'Límite seguro: {self.limite_temperatura}°C', 
                           (70, 230), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
                cv2.putText(img, f'Medición: {i+1}/{len(self.temperaturas)}', 
                           (70, 255), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
                
                # Panel de alertas
                cv2.rectangle(img, (400, 200), (750, 280), (200, 200, 200), -1)
                cv2.rectangle(img, (400, 200), (750, 280), (100, 100, 100), 1)
                
                alertas_count = len([a for a in self.alertas if a['tiempo'] <= i])
                cv2.putText(img, f'Alertas registradas: {alertas_count}', 
                           (420, 230), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
                
                if alertas_count > 0:
                    ultima_alerta = [a for a in self.alertas if a['tiempo'] <= i][-1]
                    cv2.putText(img, f'Última: {ultima_alerta["temperatura"]:.1f}°C', 
                               (420, 255), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 1)
                
                # Barra de temperatura
                cv2.putText(img, 'NIVEL DE TEMPERATURA', (50, 320), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 1)
                
                bar_width = int((temp / 40) * 650)  # Escala hasta 40°C
                cv2.rectangle(img, (50, 340), (700, 370), (200, 200, 200), -1)
                cv2.rectangle(img, (50, 340), (50 + bar_width, 370), color, -1)
                cv2.rectangle(img, (50, 340), (700, 370), (0, 0, 0), 1)
                
                # Marcas en la barra
                for mark in [0, 10, 20, 30, 40]:
                    x_pos = 50 + int((mark/40)*650)
                    cv2.line(img, (x_pos, 370), (x_pos, 380), (0, 0, 0), 1)
                    cv2.putText(img, f'{mark}°C', (x_pos-10, 400), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
                
                # Línea de límite
                limite_x = 50 + int((self.limite_temperatura/40)*650)
                cv2.line(img, (limite_x, 330), (limite_x, 380), (0, 0, 255), 2)
                cv2.putText(img, f'Límite', (limite_x-20, 325), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
                
                # Historial reciente
                cv2.rectangle(img, (50, 430), (750, 550), (240, 240, 240), -1)
                cv2.rectangle(img, (50, 430), (750, 550), (100, 100, 100), 1)
                
                cv2.putText(img, 'HISTORIAL RECIENTE:', (70, 455), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
                
                start_idx = max(0, i-6)
                for j, hist_temp in enumerate(self.temperaturas[start_idx:i+1]):
                    y_pos = 485 + j * 25
                    idx = start_idx + j
                    hist_color = (0, 0, 255) if hist_temp > self.limite_temperatura else (0, 128, 0)
                    
                    # Buscar si hay alerta en este punto
                    alerta_en_punto = any(a['tiempo'] == idx for a in self.alertas)
                    marker = "🚨" if alerta_en_punto else "●"
                    
                    texto = f'Hora {idx:2d}: {hist_temp:.1f}°C {marker}'
                    cv2.putText(img, texto, (70, y_pos), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, hist_color, 1)
                
                # Instrucciones
                cv2.putText(img, 'Controles: [Q] Salir  [P] Pausar  [R] Reanudar', 
                           (50, 580), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 100, 100), 1)
                
                if pausa:
                    cv2.putText(img, 'PAUSADO - Presiona R para reanudar', 
                               (300, 300), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                
                # Mostrar imagen
                cv2.imshow('Monitoreo de Temperatura - Almacén', img)
                
                # Control de teclado
                key = cv2.waitKey(100) & 0xFF
                if key == ord('q'):  # Salir
                    self.visualizacion_activa = False
                    break
                elif key == ord('p'):  # Pausar
                    pausa = True
                    print("⏸️ Visualización pausada")
                elif key == ord('r'):  # Reanudar
                    pausa = False
                    print("▶️ Visualización reanudada")
        
        cv2.destroyAllWindows()
        self.visualizacion_activa = False
        print("👋 Visualización finalizada")
    
    def generar_graficos_analisis(self):
        """Genera gráficos de análisis con matplotlib"""
        if not self.temperaturas:
            print("❌ No hay datos para generar gráficos")
            return
            
        print("📊 Generando gráficos de análisis...")
        
        # Crear figura con estilo profesional
        plt.style.use('seaborn-v0_8-whitegrid')
        fig = plt.figure(figsize=(16, 12))
        
        # Definir el layout de los gráficos
        gs = fig.add_gridspec(3, 2)
        
        # Gráfico 1: Evolución temporal (ocupará toda la primera fila)
        ax1 = fig.add_subplot(gs[0, :])
        ax1.plot(self.tiempos, self.temperaturas, 'b-', label='Temperatura', linewidth=2.5, alpha=0.8)
        ax1.axhline(y=self.limite_temperatura, color='r', linestyle='--', 
                   label=f'Límite seguro ({self.limite_temperatura}°C)', linewidth=2)
        ax1.fill_between(self.tiempos, self.temperaturas, self.limite_temperatura, 
                        where=np.array(self.temperaturas) > self.limite_temperatura, 
                        color='red', alpha=0.3, label='Zona crítica')
        
        # Resaltar puntos de alerta
        alertas_tiempo = [alerta['tiempo'] for alerta in self.alertas]
        alertas_temp = [alerta['temperatura'] for alerta in self.alertas]
        ax1.scatter(alertas_tiempo, alertas_temp, color='red', s=80, 
                   zorder=5, label='Alertas críticas', edgecolors='black')
        
        ax1.set_xlabel('Tiempo (horas)', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Temperatura (°C)', fontsize=12, fontweight='bold')
        ax1.set_title('Evolución de la Temperatura en el Almacén', 
                     fontsize=14, fontweight='bold', pad=20)
        ax1.legend(loc='upper right')
        ax1.grid(True, alpha=0.3)
        ax1.set_ylim(min(self.temperaturas)-2, max(self.temperaturas)+2)
        
        # Gráfico 2: Histograma
        ax2 = fig.add_subplot(gs[1, 0])
        n, bins, patches = ax2.hist(self.temperaturas, bins=12, color='skyblue', 
                                   edgecolor='black', alpha=0.7)
        
        # Colorear las barras que superan el límite
        for i, (bin_edge, patch) in enumerate(zip(bins, patches)):
            if bin_edge > self.limite_temperatura:
                patch.set_facecolor('red')
                patch.set_alpha(0.7)
        
        ax2.axvline(self.limite_temperatura, color='red', linestyle='--', 
                   label=f'Límite {self.limite_temperatura}°C', linewidth=2)
        ax2.set_xlabel('Temperatura (°C)', fontsize=11, fontweight='bold')
        ax2.set_ylabel('Frecuencia', fontsize=11, fontweight='bold')
        ax2.set_title('Distribución de Temperaturas', fontsize=12, fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Gráfico 3: Diagrama de caja
        ax3 = fig.add_subplot(gs[1, 1])
        box_plot = ax3.boxplot(self.temperaturas, vert=True, patch_artist=True,
                              boxprops=dict(facecolor='lightgreen', color='darkgreen', linewidth=2),
                              medianprops=dict(color='red', linewidth=2),
                              whiskerprops=dict(color='darkgreen', linewidth=1.5),
                              capprops=dict(color='darkgreen', linewidth=1.5),
                              flierprops=dict(marker='o', color='red', alpha=0.7))
        
        ax3.set_ylabel('Temperatura (°C)', fontsize=11, fontweight='bold')
        ax3.set_title('Diagrama de Caja - Temperaturas', fontsize=12, fontweight='bold')
        ax3.grid(True, alpha=0.3)
        
        # Gráfico 4: Tendencias (ocupará toda la tercera fila)
        ax4 = fig.add_subplot(gs[2, :])
        
        # Calcular media móvil para suavizar la tendencia
        window_size = 3
        if len(self.temperaturas) >= window_size:
            media_movil = np.convolve(self.temperaturas, np.ones(window_size)/window_size, mode='valid')
            tiempos_suavizados = self.tiempos[window_size-1:]
            ax4.plot(tiempos_suavizados, media_movil, 'g-', linewidth=3, 
                    label=f'Tendencia (media {window_size} puntos)', alpha=0.8)
        
        ax4.plot(self.tiempos, self.temperaturas, 'gray', alpha=0.4, label='Datos originales')
        ax4.axhline(y=self.limite_temperatura, color='r', linestyle='--', linewidth=2)
        ax4.scatter(alertas_tiempo, alertas_temp, color='red', s=60, zorder=5)
        
        ax4.set_xlabel('Tiempo (horas)', fontsize=12, fontweight='bold')
        ax4.set_ylabel('Temperatura (°C)', fontsize=12, fontweight='bold')
        ax4.set_title('Análisis de Tendencia y Alertas', fontsize=14, fontweight='bold')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        # Ajustar layout
        plt.tight_layout(pad=3.0)
        
        # Guardar gráfico
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f'analisis_temperatura_almacen_{timestamp}.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
        
        print(f"💾 Gráficos guardados como: {filename}")
        plt.show()
    
    def generar_reporte(self):
        """Genera reporte completo del sistema"""
        if not self.temperaturas:
            print("❌ No hay datos para generar reporte")
            return
            
        print("📋 Generando reporte del sistema...")
        
        temp_array = np.array(self.temperaturas)
        alertas_count = len(self.alertas)
        
        # Crear reporte con formato mejorado
        reporte = f"""
{'='*60}
         REPORTE FINAL DEL SISTEMA DE MONITOREO
{'='*60}

📊 DATOS ESTADÍSTICOS:
   • Total de mediciones: {len(self.temperaturas)}
   • Temperatura máxima: {temp_array.max():.2f}°C
   • Temperatura mínima: {temp_array.min():.2f}°C
   • Temperatura promedio: {temp_array.mean():.2f}°C
   • Desviación estándar: {temp_array.std():.2f}°C

🚨 ANÁLISIS DE SEGURIDAD:
   • Alertas críticas registradas: {alertas_count}
   • Porcentaje de tiempo en alerta: {(alertas_count/len(self.temperaturas))*100:.1f}%
   • Temperatura límite configurada: {self.limite_temperatura}°C
   • Máxima desviación del límite: {max(0, temp_array.max() - self.limite_temperatura):.1f}°C

📅 HISTORIAL DE ALERTAS ({min(5, alertas_count)} más recientes):
"""
        
        if alertas_count > 0:
            for i, alerta in enumerate(self.alertas[-5:]):
                reporte += f"   {i+1}. Hora {alerta['tiempo']}: {alerta['temperatura']:.1f}°C ({alerta['timestamp']})\n"
        else:
            reporte += "   No se registraron alertas críticas\n"
        
        # Evaluación del sistema
        reporte += f"""
📈 EVALUACIÓN DEL SISTEMA:
   • Estado general: {'⚠️  REQUIERE ATENCIÓN' if alertas_count > 0 else '✅ OPTIMO'}
   • Recomendación: {'Revisar sistema de refrigeración' if alertas_count > 0 else 'Sistema operando correctamente'}
"""
        
        reporte += f"\n{'='*60}"
        print(reporte)
        
        # Guardar reporte en archivo
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        with open(f"reporte_temperatura_{timestamp}.txt", "w") as f:
            f.write(reporte)
        
        print(f"💾 Reporte guardado como: reporte_temperatura_{timestamp}.txt")

def mostrar_menu():
    """Muestra el menú principal del sistema"""
    print("\n" + "="*50)
    print("    SISTEMA DE MONITOREO DE TEMPERATURA")
    print("="*50)
    print("1. 🔍 Simular datos de temperatura")
    print("2. 🎨 Visualizar en tiempo real (OpenCV)")
    print("3. 📊 Generar gráficos de análisis")
    print("4. 📋 Generar reporte completo")
    print("5. ⚙️  Configurar límite de temperatura")
    print("6. 🚪 Salir del sistema")
    print("="*50)

# Función principal mejorada
def main():
    sistema = SistemaMonitoreoTemperatura()
    
    while True:
        mostrar_menu()
        opcion = input("\nSeleccione una opción (1-6): ").strip()
        
        if opcion == "1":
            try:
                horas = int(input("Ingrese número de horas a simular (default 24): ") or "24")
                sistema.simular_sensor_temperatura(horas=horas)
                input("\n✅ Simulación completada. Presione Enter para continuar...")
            except ValueError:
                print("❌ Error: Ingrese un número válido")
                input("Presione Enter para continuar...")
                
        elif opcion == "2":
            if not sistema.temperaturas:
                print("❌ Primero debe simular datos (opción 1)")
                input("Presione Enter para continuar...")
            else:
                sistema.visualizar_datos_opencv()
                
        elif opcion == "3":
            if not sistema.temperaturas:
                print("❌ Primero debe simular datos (opción 1)")
                input("Presione Enter para continuar...")
            else:
                sistema.generar_graficos_analisis()
                input("\n✅ Gráficos generados. Presione Enter para continuar...")
                
        elif opcion == "4":
            if not sistema.temperaturas:
                print("❌ Primero debe simular datos (opción 1)")
                input("Presione Enter para continuar...")
            else:
                sistema.generar_reporte()
                input("\nPresione Enter para continuar...")
                
        elif opcion == "5":
            try:
                nuevo_limite = float(input(f"Límite actual: {sistema.limite_temperatura}°C\nNuevo límite: "))
                sistema.limite_temperatura = nuevo_limite
                print(f"✅ Límite actualizado a {nuevo_limite}°C")
                input("Presione Enter para continuar...")
            except ValueError:
                print("❌ Error: Ingrese un número válido")
                input("Presione Enter para continuar...")
                
        elif opcion == "6":
            print("👋 ¡Hasta luego! Sistema cerrado.")
            break
            
        else:
            print("❌ Opción no válida. Por favor, seleccione 1-6.")
            input("Presione Enter para continuar...")

# Ejecutar el sistema
if __name__ == "__main__":
    main()