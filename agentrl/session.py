import threading
from .trainer import TrainingSession
from .engine import run
class Session(TrainingSession):
    def start(self,config):
        with self.lock:
            if self.thread and self.thread.is_alive(): return False
            self.stop_event.clear(); self.pause_event.clear(); self.state={'status':'running','step':0,'episode':0,'update':0,'history':[],'network':None,'losses':None,'gradients':None,'environment':None,'config':config,'error':None}
            self.thread=threading.Thread(target=self.worker,args=(config,),daemon=True); self.thread.start()
        return True
    def worker(self,config):
        def ready():
            while self.pause_event.is_set() and not self.stop_event.is_set(): self.stop_event.wait(.05)
            return not self.stop_event.is_set()
        try:
            run(config,self.publish,ready,self.stop_event.wait); self.publish(status='stopped' if self.stop_event.is_set() else 'completed')
        except Exception as e: self.publish(status='error',error=f'{type(e).__name__}: {e}')
