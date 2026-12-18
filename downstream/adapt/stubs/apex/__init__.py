# Minimal stand-in for the apex package (amp submodule only). ADAPT imports `from apex import amp` but the
# fine-tuning script never calls it (it uses torch.cuda.amp); real apex needs nvcc to build.
