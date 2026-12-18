# Minimal stand-in for deepspeed. ADAPT imports it at module load time but only calls deepspeed.initialize()
# under distributed training, which the single-process fine-tuning script does not use; real deepspeed needs
# nvcc to build its ops.
__version__ = "0.0.0-stub"


def initialize(*args, **kwargs):
    raise RuntimeError("deepspeed is stubbed for ADAPT fine-tuning; use torch.cuda.amp instead of deepspeed.initialize().")
