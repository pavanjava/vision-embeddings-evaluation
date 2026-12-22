"""One class per embedding model. To add a model: subclass EmbeddingModel here,
then add a three-line Ingester and Query subclass."""

import gc
from functools import cached_property


def _device() -> str:
    import torch

    return "mps" if torch.backends.mps.is_available() else "cpu"


class EmbeddingModel:
    name: str  # Hugging Face id
    folder: str  # blob folder
    collection: str  # Qdrant collection

    @cached_property
    def model(self):
        return self.load()

    def load(self):
        raise NotImplementedError

    def unload(self):
        """Free memory before the 12B LLM runs."""
        import torch

        self.__dict__.pop("model", None)
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()


class GemmaModel(EmbeddingModel):
    name = "google/embeddinggemma-2"
    folder = "embeddinggemma-2"
    collection = "ve_embeddinggemma2"

    def load(self):
        import torch
        from sentence_transformers import SentenceTransformer

        # float32: the model card warns that fp16 silently degrades embeddings
        return SentenceTransformer(
            self.name, device=_device(), config_kwargs={"audio_config": None},
            model_kwargs={"dtype": torch.float32},
        )

    def embed_images(self, images):
        return self.model.encode(images, batch_size=1, normalize_embeddings=True)

    def embed_query(self, text):
        return self.model.encode(text, prompt_name="SearchQuery", normalize_embeddings=True)


class QwenModel(EmbeddingModel):
    name = "Qwen/Qwen3-VL-Embedding-2B"
    folder = "qwen3-vl-2b"
    collection = "ve_qwen3vl_2b"

    def load(self):
        import torch
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(self.name, device=_device(), model_kwargs={"dtype": torch.bfloat16})

    def embed_images(self, images):
        return self.model.encode([{"image": i} for i in images], batch_size=1, normalize_embeddings=True)

    def embed_query(self, text):
        return self.model.encode(text, normalize_embeddings=True)


class GraniteModel(EmbeddingModel):
    """Uses Granite's single-vector (dense) head, not its multi-vector one."""

    name = "ibm-granite/granite-embedding-748m-vision-r2"
    folder = "granite-r2"
    collection = "ve_granite_r2"

    def load(self):
        import torch
        from sentence_transformers import MultiVectorEncoder

        return MultiVectorEncoder(
            self.name, device=_device(), trust_remote_code=True, model_kwargs={"dtype": torch.bfloat16}
        )

    def _dense(self, encode, inputs):
        import torch

        out = encode(inputs, output_value=None, batch_size=1)
        return torch.stack([o["sentence_embedding"].float().cpu() for o in out]).numpy()

    def embed_images(self, images):
        return self._dense(self.model.encode_document, images)

    def embed_query(self, text):
        return self._dense(self.model.encode_query, [text])[0]


class GraniteMultiModel(GraniteModel):
    """Granite's multi-vector head: ~600 x 128-d vectors per page, scored with MaxSim."""

    folder = "granite-r2-multi"
    collection = "ve_granite_r2_multi"

    def _multi(self, encode, inputs):
        return [v.float().cpu().numpy() for v in encode(inputs, batch_size=1)]

    def embed_images(self, images):
        return self._multi(self.model.encode_document, images)

    def embed_query(self, text):
        return self._multi(self.model.encode_query, [text])[0]
