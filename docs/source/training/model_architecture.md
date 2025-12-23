# Model Architecture Modification

This guide explains how to access and modify the Qwen3 model's source code for architectural improvements and custom fine-tuning.

## Overview

The Qwen3 model implementation is hosted on Hugging Face, and the source code files are included with each model checkpoint. These files include:
- `modeling_qwen3.py` - The core model architecture implementation
- `configuration_qwen3.py` - Model configuration classes
- Other supporting files for tokenization and generation

## Accessing the Model Source Code

There are several ways to access the Qwen3 model source code:

### Method 1: Download from Hugging Face Model Repository

You can directly access the model files on Hugging Face. For example, for Qwen3-8B:

1. Visit the model page: https://huggingface.co/Qwen/Qwen3-8B
2. Navigate to the "Files and versions" tab
3. Download the following files:
   - `modeling_qwen3.py`
   - `configuration_qwen3.py`
   - `tokenization_qwen3.py` (if available)
   - `generation_config.json`
   - `config.json`

### Method 2: Use huggingface-cli

Download the entire model repository including source files:

```bash
huggingface-cli download Qwen/Qwen3-8B --local-dir ./Qwen3-8B
```

The modeling files will be in the `./Qwen3-8B` directory.

### Method 3: Access from Cached Files

When you load a model with `transformers`, it caches the files locally. You can find them at:

```bash
# Linux/Mac
~/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/<hash>/

# Windows
C:\Users\<username>\.cache\huggingface\hub\models--Qwen--Qwen3-8B\snapshots\<hash>\
```

### Method 4: Clone from Hugging Face Git Repository

Clone the entire model repository using git:

```bash
git lfs install
git clone https://huggingface.co/Qwen/Qwen3-8B
```

This will download all files including the model weights and source code.

## Modifying the Model Architecture

Once you have access to the source files, you can modify the architecture:

### Step 1: Create a Custom Model Directory

Create a new directory for your modified model:

```bash
mkdir custom_qwen3
cd custom_qwen3
```

### Step 2: Copy and Modify Source Files

Copy the source files and make your modifications:

```bash
# Copy the necessary files
cp /path/to/Qwen3-8B/modeling_qwen3.py .
cp /path/to/Qwen3-8B/configuration_qwen3.py .
cp /path/to/Qwen3-8B/config.json .
cp /path/to/Qwen3-8B/generation_config.json .
# Copy tokenizer files as well
cp /path/to/Qwen3-8B/tokenizer* .
cp /path/to/Qwen3-8B/vocab.json .
cp /path/to/Qwen3-8B/merges.txt .
```

Now edit `modeling_qwen3.py` to implement your architectural changes. For example:

```python
# Example: Adding a custom layer or modifying attention mechanism
class Qwen3Attention(nn.Module):
    def __init__(self, config: Qwen3Config, layer_idx: int):
        super().__init__()
        # Your custom modifications here
        # ... existing code ...
        
        # Add custom components
        self.custom_projection = nn.Linear(config.hidden_size, config.hidden_size)
    
    def forward(self, ...):
        # Implement your custom forward pass
        pass
```

### Step 3: Update Configuration (Optional)

If you added new hyperparameters, update `configuration_qwen3.py` and `config.json`:

```python
class Qwen3Config(PretrainedConfig):
    def __init__(
        self,
        # ... existing parameters ...
        custom_param=None,  # Add your custom parameters
        **kwargs,
    ):
        # ... existing initialization ...
        self.custom_param = custom_param
```

Update `config.json` accordingly:
```json
{
  "custom_param": "value",
  ...
}
```

## Using Modified Model for Training

### Method 1: Load from Local Directory

Load your modified model directly from the local directory:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig

# Load from your custom directory
config = AutoConfig.from_pretrained("./custom_qwen3", trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3-8B",  # Load pretrained weights
    config=config,     # Use custom config
    trust_remote_code=True
)
tokenizer = AutoTokenizer.from_pretrained("./custom_qwen3", trust_remote_code=True)
```

### Method 2: Import as Local Module

Place your modified files in your project and import directly:

```python
import sys
sys.path.insert(0, './custom_qwen3')

from modeling_qwen3 import Qwen3ForCausalLM
from configuration_qwen3 import Qwen3Config

# Initialize with custom implementation
config = Qwen3Config.from_pretrained("./custom_qwen3")
model = Qwen3ForCausalLM.from_pretrained(
    "Qwen/Qwen3-8B",
    config=config,
    trust_remote_code=True
)
```

### Method 3: Use with Training Frameworks

Most training frameworks support custom models. For example, with **LLaMA-Factory**:

```bash
# Place your modified files in a model directory
mkdir -p models/custom_qwen3
cp custom_qwen3/* models/custom_qwen3/

# Update your training script to use the custom model path
llamafactory-cli train \
    --model_name_or_path ./models/custom_qwen3 \
    --trust_remote_code True \
    # ... other training arguments ...
```

With **Axolotl**, update your config YAML:

```yaml
base_model: ./custom_qwen3
trust_remote_code: true
model_type: llama  # or appropriate type
```

## Important Considerations

### 1. Trust Remote Code

When using custom modeling files, you must set `trust_remote_code=True`. This tells transformers to execute the custom Python code.

```python
model = AutoModelForCausalLM.from_pretrained(
    "path/to/model",
    trust_remote_code=True  # Required for custom code
)
```

### 2. Weight Compatibility

If you modify the architecture significantly:
- You may need to handle weight initialization for new components
- Existing pretrained weights must be compatible with your modified architecture
- Consider implementing a weight conversion function if the architecture changes significantly

```python
# Example: Load partial weights and initialize new components
model = Qwen3ForCausalLM(config)
pretrained_dict = torch.load("pytorch_model.bin")
model_dict = model.state_dict()

# Filter out incompatible keys
pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict and v.size() == model_dict[k].size()}
model_dict.update(pretrained_dict)
model.load_state_dict(model_dict)
```

### 3. License Compliance

Ensure your modifications comply with the Apache 2.0 license under which Qwen3 models are released.

### 4. Testing Modified Models

Before training, test your modified model:

```python
# Quick sanity check
model.eval()
test_input = torch.randint(0, config.vocab_size, (1, 10))
with torch.no_grad():
    output = model(test_input)
print("Model forward pass successful!")
```

## Example: Complete Workflow

Here's a complete example of modifying and using the model:

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig

# 1. Load the original model files to your custom directory
# (Assume files are already copied to ./custom_qwen3)

# 2. Modify modeling_qwen3.py with your changes
# (Edit the file manually)

# 3. Load and test the modified model
config = AutoConfig.from_pretrained("./custom_qwen3", trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3-8B",
    config=config,
    trust_remote_code=True,
    torch_dtype=torch.bfloat16,
    device_map="auto"
)
tokenizer = AutoTokenizer.from_pretrained("./custom_qwen3", trust_remote_code=True)

# 4. Test the model
messages = [{"role": "user", "content": "Hello!"}]
text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer([text], return_tensors="pt").to(model.device)

with torch.no_grad():
    outputs = model.generate(**inputs, max_new_tokens=100)
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(response)

# 5. Use with training framework
# Now you can use this model with any training framework by pointing to ./custom_qwen3
```

## Common Modifications

Here are some common architectural modifications:

### Adding Custom Attention Mechanisms

```python
class CustomAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        # Implement your attention variant
        # e.g., sparse attention, local attention, etc.
```

### Modifying MoE (Mixture of Experts) Architecture

For MoE models like Qwen3-235B-A22B:

```python
class Qwen3MoE(nn.Module):
    def __init__(self, config):
        super().__init__()
        # Modify expert count, routing strategy, etc.
        self.num_experts = config.num_experts  # Customize this
        # ... implementation ...
```

### Adding Custom Layers

```python
class Qwen3DecoderLayer(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        # Add custom preprocessing/postprocessing layers
        self.custom_layer = CustomLayerClass(config)
        # ... existing layers ...
```

## Resources

- [Hugging Face Transformers Documentation](https://huggingface.co/docs/transformers)
- [Qwen3 Model Cards on Hugging Face](https://huggingface.co/collections/Qwen/qwen3-67dd247413f0e2e4f653967f)
- [Training Documentation](./axolotl.md)
- [Fine-tuning with LLaMA-Factory](./llama_factory.md)

## Troubleshooting

### Issue: "Can't find module 'modeling_qwen3'"

**Solution**: Ensure `trust_remote_code=True` is set, or add the directory to Python path:
```python
import sys
sys.path.insert(0, '/path/to/custom_qwen3')
```

### Issue: "Weight size mismatch"

**Solution**: Your architectural changes are incompatible with pretrained weights. You need to either:
1. Initialize the new components randomly
2. Implement a weight conversion function
3. Start training from scratch (not recommended)

### Issue: "CUDA out of memory" after modifications

**Solution**: Your modifications may have increased memory requirements. Consider:
1. Using gradient checkpointing
2. Reducing batch size
3. Using quantization (8-bit or 4-bit loading)

```python
from transformers import BitsAndBytesConfig

quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16
)

model = AutoModelForCausalLM.from_pretrained(
    "./custom_qwen3",
    quantization_config=quantization_config,
    trust_remote_code=True
)
```

## Next Steps

After modifying the model architecture:

1. **Test thoroughly**: Verify your modifications work correctly
2. **Fine-tune**: Use training frameworks to adapt the model to your data
3. **Evaluate**: Benchmark your modified model against the original
4. **Share**: Consider contributing improvements back to the community

For more information on fine-tuning, see our [training guides](./axolotl.md).
