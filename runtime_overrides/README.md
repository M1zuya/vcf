# Runtime overrides

These files are project-specific runtime overrides for directories that are
normally ignored or maintained as nested vendor repositories.

Apply the Wav2Lip override after cloning:

```bash
cp runtime_overrides/wav2lip384x384/inference_server_v6.py \
  wav2lip384x384/inference_server_v6.py
```
