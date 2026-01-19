import cv2
import threading
import time
import os

class VideoReader:
    """
    Threaded VideoReader that always holds the latest frame.
    This prevents buffer accumulation effectively reducing latency for RTSP streams.
    For video files, it mimics "skipping" frames if processing is slow.
    """
    def __init__(self, src, loop=False, reconnect=True):
        self.src = src
        self.loop = loop
        self.reconnect = reconnect
        
        # Determine if RTSP
        self.is_rtsp = isinstance(src, str) and (src.startswith("rtsp") or src.startswith("http"))
        
        # Set RTSP options if needed
        if self.is_rtsp:
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
            
        self.cap = cv2.VideoCapture(self.src)
        
        self.lock = threading.Lock()
        self.latest_frame = None
        self.status = False  # True if we have a valid frame
        self.running = True
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()

    def _update(self):
        while self.running:
            if self.cap.isOpened():
                ret, frame = self.cap.read()
                if ret:
                    with self.lock:
                        self.latest_frame = frame
                        self.status = True
                else:
                    # End of stream or error
                    with self.lock:
                        self.status = False
                        
                    if self.loop:
                        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    elif self.reconnect and self.is_rtsp:
                         # Attempt reconnection for RTSP
                         print(f"⚠️ Connection lost to {self.src}, reconnecting...")
                         self.cap.release()
                         time.sleep(2)
                         self.cap = cv2.VideoCapture(self.src)
                    else:
                        # For static files without loop, we might just stop or wait
                        time.sleep(0.1)
            else:
                 # Cap not opened, try to open
                 if self.reconnect:
                     print(f"⚠️ Reconnecting to {self.src}...")
                     time.sleep(2)
                     self.cap = cv2.VideoCapture(self.src)
                 else:
                     time.sleep(0.1)

    def read(self):
        with self.lock:
            # Return copy? Or reference? Reference is faster, but tread carefully if writing.
            # Usually strict read-only usage is fine.
            return self.status, self.latest_frame

    def release(self):
        self.running = False
        if self.thread.is_alive():
            self.thread.join(timeout=1)
        if self.cap:
            self.cap.release()

    def isOpened(self):
        return self.cap.isOpened()
