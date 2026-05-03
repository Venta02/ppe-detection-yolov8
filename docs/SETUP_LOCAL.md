# Local Development Setup

This guide describes how to configure a local development environment for training YOLOv8n on resource-constrained hardware. The reference configuration is a laptop with 8 GB RAM and an NVIDIA RTX 3050 6 GB, but the same principles apply to any system within similar specifications.

## Hardware Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| RAM | 8 GB | 16 GB |
| GPU | NVIDIA RTX 3050 (6 GB VRAM) | NVIDIA RTX 3060 (12 GB VRAM) |
| Storage | 20 GB free | 50 GB free (SSD) |
| OS | Windows 10/11 with WSL2 | Windows 11 with WSL2 |

## Prerequisites

The following components must be installed and configured before proceeding:

- Windows Subsystem for Linux 2 (WSL2)
- Docker Desktop with WSL2 integration enabled
- NVIDIA GPU drivers (latest stable release)
- NVIDIA Container Toolkit (installed automatically with Docker Desktop)

## System Configuration

### 1. Configure Windows Pagefile

A larger pagefile is required to compensate for limited physical RAM. Insufficient virtual memory is the most common cause of training failures on 8 GB systems.

1. Press `Win + R`, enter `sysdm.cpl`, and press Enter
2. Navigate to **Advanced** → **Performance** → **Settings**
3. Select the **Advanced** tab and click **Change** under Virtual memory
4. Uncheck **Automatically manage paging file size for all drives**
5. Select the C: drive and choose **Custom size**:
   - Initial size: `8192 MB`
   - Maximum size: `16384 MB`
6. Click **Set**, confirm with **OK**, and restart the system

### 2. Configure WSL2 Resource Allocation

Create or edit the WSL2 configuration file via PowerShell:

```powershell
notepad $env:USERPROFILE\.wslconfig
```

Apply the following configuration, optimized for 8 GB host systems:

```ini
[wsl2]
memory=6GB
processors=4
swap=4GB
localhostForwarding=true
```

> **Note:** The `memory=6GB` allocation is intentional. Reserving 2 GB for the Windows host prevents system instability during long-running training jobs.

### 3. Restart WSL

Apply the configuration changes by restarting WSL via PowerShell (as Administrator):

```powershell
wsl --shutdown
```

Wait approximately 15 seconds, then restart Docker Desktop.

### 4. Verify Configuration

Open a WSL terminal and confirm the memory allocation:

```bash
free -h
```

The total memory should report approximately 5.5–6 GB.

## Container Deployment

Run the development container with the following configuration:

```bash
cd /mnt/c/Users/luqman_Arif/nothing/DockerProjects/PytorchGPU

docker run --gpus all -it \
  -p 8888:8888 \
  -p 8501:8501 \
  --shm-size=2g \
  --memory=5g \
  -v $(pwd):/app \
  my-pytorch-gpu-jupyter
```

### Flag Reference

| Flag | Purpose |
|------|---------|
| `--gpus all` | Enables GPU passthrough |
| `-p 8888:8888` | Exposes Jupyter Notebook |
| `-p 8501:8501` | Exposes Streamlit application |
| `--shm-size=2g` | Allocates shared memory for PyTorch DataLoader workers |
| `--memory=5g` | Caps container memory to preserve host stability |
| `-v $(pwd):/app` | Mounts the project directory into the container |

The default `--shm-size` of 64 MB is insufficient for multi-worker DataLoader operations and must be increased explicitly.

## Pre-Training Checklist

To maximize available resources, close non-essential applications before initiating training. Use Task Manager to verify that at least 3 GB of memory is free.

| Application | Recommendation |
|-------------|----------------|
| Web browsers | Close all non-essential tabs |
| Communication apps (Discord, Slack, Teams) | Close |
| Media applications (Spotify, streaming) | Close |
| Game launchers (Steam, Epic, etc.) | Close |
| IDEs (VS Code, etc.) | Close if not actively used |
| Real-time antivirus scanning | Consider temporary suspension |

## Troubleshooting

### Kernel Crash or "OSError: No space left on device"

The container has exhausted available resources. Restart with the recommended `--shm-size=2g --memory=5g` flags as documented above.

### CUDA Out of Memory (OOM)

Reduce training parameters in the notebook:

- Decrease image size: `imgsz=480` → `imgsz=320`
- Decrease batch size: `batch=4` → `batch=2`
- If issues persist, refer to the fallback configuration in the training notebook.

### Slow Training Performance (>30 seconds per batch)

This typically indicates RAM exhaustion and reliance on disk swap. Verify memory usage via Task Manager. If usage exceeds 90%, close additional applications or restart the system.

### "data.yaml not found"

The notebook includes automatic dataset detection. Ensure the dataset has been extracted to `/app/Code/ppe-detection/data/`.

### Container Inaccessible from Browser

Confirm the `-p 8888:8888` flag is included in the run command. Access Jupyter at `http://localhost:8888`.

### Memory Allocation Not Applied After `.wslconfig` Edit

WSL may not have fully restarted. Execute the following in PowerShell (as Administrator):

```powershell
wsl --shutdown
Get-Service LxssManager | Restart-Service
```

If the issue persists, restart the system.

## Expected Training Duration

Benchmarks based on the reference hardware configuration:

| Stage | Duration |
|-------|----------|
| Container setup and dependency installation | ~5 minutes |
| Dataset exploration | ~2 minutes |
| Pre-training sanity check | ~1 minute |
| YOLOv8n training (80 epochs) | 1.5–2.5 hours |
| Evaluation and ONNX export | ~5 minutes |
| Streamlit demo configuration | ~1 hour |
| **Total** | **~3–4 hours** |

During training, the system should not be used for memory-intensive tasks. Lightweight activities (documentation, reading) remain feasible.

## Optimization Recommendations

### Long-Running Training Sessions

For training sessions exceeding one hour:

- Connect the laptop to AC power
- Set the power plan to **High Performance**
- Disable sleep mode while connected to power (Settings → System → Power)

### Training Monitoring

Two recommended approaches:

- **Web interface:** Open Jupyter (`localhost:8888`) alongside TensorBoard or Weights & Biases (if configured)
- **Terminal:** Monitor GPU utilization in real time:

```bash
watch -n 5 nvidia-smi
```

### Improving Model Performance

If validation mAP falls below 0.7, consider the following adjustments in order of impact:

1. Increase training epochs to 100–120
2. Enable full mosaic augmentation: `mosaic=1.0`
3. Increase image resolution: `imgsz=640` (verify VRAM availability)
4. Add MixUp augmentation: `mixup=0.15`

## Alternative: Cloud Training with Google Colab

For environments where local training is not feasible, Google Colab provides a viable alternative:

| Resource | Specification |
|----------|--------------|
| GPU | NVIDIA T4 (16 GB VRAM) |
| RAM | 12 GB |
| Cost | Free tier available |
| Session limit | 12 hours |

Training typically completes 3–4× faster on Colab compared to the reference local configuration. Migration instructions are available in [`scripts/colab_training.md`](../scripts/colab_training.md).

## Additional Resources

- [Project README](../README.md)
- [Quickstart Guide](../QUICKSTART.md)
- [Hugging Face Spaces Deployment](../scripts/deploy_huggingface.md)
