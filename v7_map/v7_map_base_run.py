"""v7 작업 9: 저장소의 기준선(프롬프트 없는 ViLT, vilt/modules/vilt_module.py — 저장소 __init__에 주석으로 남아 있는 모듈)으로 run.py를 그대로 실행.
저장소 코드는 바꾸지 않고, import된 클래스만 바꿔 끼운다. 사용법은 run.py와 같다(sacred 인자)."""
import runpy
import torchmetrics  # transformers보다 먼저 import(torchmetrics가 import 시 find_spec("transformers")를 부르는데, transformers가 먼저 올라와 있으면 __spec__ None으로 실패)
import vilt.modules
import vilt.modules.vilt_module as B
vilt.modules.ViLTransformerSS = B.ViLTransformerSS
runpy.run_path("run.py", run_name="__main__")
