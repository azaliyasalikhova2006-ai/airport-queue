import cv2
import time
from datetime import datetime


class AirportQueueMonitor:
    def __init__(self):
        # Константы
        self.MAX_QUEUE = 15
        self.ALERT_DELAY = 60

        # Инициализация объектов
        self.face_cascade = self._load_face_cascade()
        self.cap = None
        self.last_alert_time = 0

    def _load_face_cascade(self):
        """Загружает классификатор лиц"""
        try:
            cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            )
            if cascade.empty():
                raise ValueError("Classifier loading failed")
            return cascade
        except Exception as e:
            print(f"Error loading classifier: {e}")
            return None

    def _process_frame(self, frame):
        """Обрабатывает кадр и возвращает количество лиц"""
        if frame is None or self.face_cascade is None:
            return 0

        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)
            return len(faces)
        except Exception as e:
            print(f"Frame processing error: {e}")
            return 0

    def _draw_info(self, frame, queue_size):
        """Добавляет информацию на кадр"""
        try:
            # Рисуем рамки вокруг лиц
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)
            for (x, y, w, h) in faces:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

            # Добавляем текст
            cv2.putText(frame, f"Людей: {queue_size}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            if queue_size > self.MAX_QUEUE:
                cv2.putText(frame, "ОЧЕРЕДЬ ПЕРЕПОЛНЕНА!", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            return frame
        except Exception as e:
            print(f"Drawing error: {e}")
            return frame

    def _send_alert(self, queue_size):
        """Отправляет уведомление"""
        try:
            timestamp = datetime.now().strftime("%H:%M:%S")
            print(f"[{timestamp}] Тревога! В очереди: {queue_size} человек")
            self.last_alert_time = time.time()
        except Exception as e:
            print(f"Alert error: {e}")

    def run(self):
        """Основной цикл программы"""
        if self.face_cascade is None:
            print("Ошибка инициализации системы")
            return

        try:
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                print("Не удалось подключиться к камере")
                return

            print("Система мониторинга запущена. Нажмите ESC для выхода...")

            while True:
                ret, frame = self.cap.read()
                if not ret:
                    print("Ошибка чтения кадра")
                    time.sleep(1)
                    continue

                queue_size = self._process_frame(frame)
                frame = self._draw_info(frame, queue_size)

                if queue_size > self.MAX_QUEUE and time.time() - self.last_alert_time > self.ALERT_DELAY:
                    self._send_alert(queue_size)

                cv2.imshow("Airport Queue Monitoring", frame)

                if cv2.waitKey(1) == 27:  # ESC для выхода
                    break

        except Exception as e:
            print(f"Произошла ошибка: {e}")
        finally:
            if self.cap is not None:
                self.cap.release()
            cv2.destroyAllWindows()
            print("Работа системы завершена")


if __name__ == "__main__":
    monitor = AirportQueueMonitor()
    monitor.run()