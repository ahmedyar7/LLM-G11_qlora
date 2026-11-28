## Hugging Face Deployment Issues

### Issue: Python Version Incompatibility

- **Problem:** Hugging Face Spaces failed to install Transformers 5.23.0.
- **Cause:** The default Python 3.10 environment was incompatible with the required Transformers version.
- **Solution:** Configured Python 3.12 in the Space README metadata.
- **Status:** Resolved.

### Issue: CUDA Initialization Before Spaces Import

- **Problem:** Runtime error during application startup.
- **Cause:** PyTorch initialized CUDA before importing the Hugging Face Spaces package.
- **Solution:** Imported the `spaces` package before PyTorch and other CUDA-related packages.
- **Status:** Import-order fix applied.

### Issue: Adapter Loading Failure on CPU

- **Problem:** The application returned `RuntimeError: No CUDA GPUs are available`.
- **Cause:** PEFT attempted to load adapter weights onto a CUDA device despite using CPU hosting.
- **Solution:** Explicitly configured CPU device mapping and set `torch_device="cpu"` when loading both adapters.
- **Status:** Resolved and tested successfully.

### Issue: Slow Inference and Blank Outputs

- **Problem:** The interface initially displayed no comparison results.
- **Cause:** Model initialization delays and adapter-loading failure.
- **Solution:** Fixed adapter loading, added loading-status indicators and reduced maximum generated tokens from 96 to 48.
- **Status:** Successful response generation verified for all three models.

### Deployment Limitation

The free Hugging Face Space uses FP32 CPU inference for all three models. The original FP16 and NF4 GPU experiments remain separate from the live demonstration.
