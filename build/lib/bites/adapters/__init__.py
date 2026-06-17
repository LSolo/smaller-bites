"""Model adapters for different inference backends."""

import torch
import torch.nn as nn
from typing import Optional, Dict, Any, List
from abc import ABC, abstractmethod


class BaseAdapter(ABC):
    """Base class for model framework adapters."""
    
    def __init__(self, model_name: str, device: str = "auto"):
        self.model_name = model_name
        self.device = device
        self._model = None
        self._tokenizer = None
        self.eos_token_id = None
    
    @abstractmethod
    def load(self):
        """Load the model and tokenizer."""
        pass
    
    @abstractmethod
    def unload(self):
        """Unload model from memory."""
        pass
    
    @abstractmethod
    def tokenize(self, text: str) -> torch.Tensor:
        """Tokenize text to tensor."""
        pass
    
    @abstractmethod
    def decode(self, token_ids: torch.Tensor) -> str:
        """Decode token IDs to text."""
        pass
    
    @abstractmethod
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Forward pass through model."""
        pass
    
    @abstractmethod
    def get_num_layers(self) -> int:
        """Get number of layers in model."""
        pass
    
    @abstractmethod
    def get_layer(self, layer_idx: int) -> nn.Module:
        """Get a specific layer by index."""
        pass
    
    @abstractmethod
    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Get embeddings for input IDs."""
        pass
    
    @abstractmethod
    def lm_head(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Apply language model head to get logits."""
        pass


class TransformersAdapter(BaseAdapter):
    """Adapter for HuggingFace Transformers models."""
    
    def __init__(
        self,
        model_name: str,
        device: str = "auto",
        quantization: Optional[str] = None,
        trust_remote_code: bool = False,
    ):
        super().__init__(model_name, device)
        self.quantization = quantization
        self.trust_remote_code = trust_remote_code
    
    def load(self):
        """Load model using transformers."""
        from transformers import AutoModelForCausalLM, AutoTokenizer
        
        print(f"Loading {self.model_name} with transformers...")
        
        # Load tokenizer
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=self.trust_remote_code,
        )
        
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        
        self.eos_token_id = self._tokenizer.eos_token_id
        
        # Load model with optional quantization
        load_kwargs = {
            "torch_dtype": torch.float16 if self.device == "cuda" else torch.float32,
            "trust_remote_code": self.trust_remote_code,
        }
        
        if self.quantization == "8bit" and self.device == "cuda":
            load_kwargs["load_in_8bit"] = True
            load_kwargs["device_map"] = "auto"
        elif self.quantization == "4bit" and self.device == "cuda":
            load_kwargs["load_in_4bit"] = True
            load_kwargs["device_map"] = "auto"
        else:
            load_kwargs["device_map"] = self.device if self.device != "auto" else None
        
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            **load_kwargs
        )
        
        if self.quantization not in ["8bit", "4bit"]:
            self._model = self._model.to(self.device)
        
        self._model.eval()
        print(f"✓ Model loaded: {self._model.config.num_hidden_layers} layers")
    
    def unload(self):
        """Unload model."""
        if self._model is not None:
            del self._model
            self._model = None
        if self._tokenizer is not None:
            del self._tokenizer
            self._tokenizer = None
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    def tokenize(self, text: str) -> torch.Tensor:
        """Tokenize text."""
        tokens = self._tokenizer(text, return_tensors="pt")
        return tokens.input_ids.to(self.device)
    
    def decode(self, token_ids: torch.Tensor) -> str:
        """Decode tokens."""
        return self._tokenizer.decode(token_ids, skip_special_tokens=True)
    
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        with torch.no_grad():
            outputs = self._model(input_ids)
            return outputs.logits
    
    def get_num_layers(self) -> int:
        """Get number of layers."""
        return self._model.config.num_hidden_layers
    
    def get_layer(self, layer_idx: int) -> nn.Module:
        """Get layer by index."""
        return self._model.model.layers[layer_idx]
    
    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Get embeddings."""
        return self._model.model.embed_tokens(input_ids)
    
    def lm_head(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Apply LM head."""
        return self._model.lm_head(hidden_states)
    
    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 100, **kwargs) -> str:
        """Generate text."""
        with torch.no_grad():
            outputs = self._model.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                pad_token_id=self._tokenizer.pad_token_id,
                eos_token_id=self._tokenizer.eos_token_id,
                **kwargs
            )
        return self.decode(outputs[0])


class LlamaCppAdapter(BaseAdapter):
    """Adapter for llama.cpp GGUF models."""
    
    def __init__(self, model_path: str, device: str = "cpu", n_gpu_layers: int = 0):
        super().__init__(model_path, device)
        self.model_path = model_path
        self.n_gpu_layers = n_gpu_layers
    
    def load(self):
        """Load GGUF model with llama-cpp-python."""
        try:
            from llama_cpp import Llama
        except ImportError:
            raise ImportError("llama-cpp-python not installed. Run: pip install llama-cpp-python")
        
        print(f"Loading GGUF model: {self.model_path}")
        
        self._model = Llama(
            model_path=self.model_path,
            n_gpu_layers=self.n_gpu_layers,
            verbose=False
        )
        
        self.eos_token_id = self._model.token_eos()
    
    def unload(self):
        """Unload model."""
        if self._model is not None:
            del self._model
            self._model = None
    
    def tokenize(self, text: str) -> torch.Tensor:
        """Tokenize with llama.cpp tokenizer."""
        tokens = self._model.tokenize(text.encode())
        return torch.tensor([tokens])
    
    def decode(self, token_ids: torch.Tensor) -> str:
        """Decode tokens."""
        return self._model.detokenize(token_ids.tolist()).decode()
    
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Forward pass through GGUF model."""
        # llama.cpp handles forward internally
        tokens = input_ids[0].tolist()
        self._model.eval(tokens)
        logits = self._model.logits
        return torch.tensor(logits).unsqueeze(0)
    
    def get_num_layers(self) -> int:
        """Get number of layers."""
        return self._model.n_layers()
    
    def get_layer(self, layer_idx: int) -> nn.Module:
        """Not directly accessible in GGUF."""
        raise NotImplementedError("Layer access not supported for GGUF models")
    
    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Get embeddings."""
        # llama.cpp doesn't expose embeddings directly
        raise NotImplementedError("Embeddings not directly accessible in GGUF")
    
    def lm_head(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Apply LM head."""
        raise NotImplementedError("LM head not directly accessible in GGUF")


class ONNXAdapter(BaseAdapter):
    """Adapter for ONNX Runtime models."""
    
    def __init__(self, model_path: str, device: str = "cpu"):
        super().__init__(model_path, device)
        self.model_path = model_path
        self.session = None
    
    def load(self):
        """Load ONNX model."""
        try:
            import onnxruntime as ort
        except ImportError:
            raise ImportError("onnxruntime not installed. Run: pip install onnxruntime")
        
        providers = ["CUDAExecutionProvider"] if self.device == "cuda" else ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(self.model_path, providers=providers)
    
    def unload(self):
        """Unload model."""
        self.session = None
    
    def tokenize(self, text: str) -> torch.Tensor:
        """Tokenize using external tokenizer."""
        raise NotImplementedError("ONNX adapter requires external tokenizer")
    
    def decode(self, token_ids: torch.Tensor) -> str:
        """Decode using external tokenizer."""
        raise NotImplementedError("ONNX adapter requires external tokenizer")
    
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Run ONNX inference."""
        input_name = self.session.get_inputs()[0].name
        outputs = self.session.run(None, {input_name: input_ids.numpy()})
        return torch.from_numpy(outputs[0])
    
    def get_num_layers(self) -> int:
        """Get number of layers from ONNX model."""
        # Would need to inspect model structure
        return 0
    
    def get_layer(self, layer_idx: int) -> nn.Module:
        """Not supported in ONNX."""
        raise NotImplementedError("Layer access not supported for ONNX models")
    
    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Not directly accessible in ONNX."""
        raise NotImplementedError("Embeddings not directly accessible in ONNX")
    
    def lm_head(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Not directly accessible in ONNX."""
        raise NotImplementedError("LM head not directly accessible in ONNX")
