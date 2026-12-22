"""Text side of the same four embedding models, with the same query prompts as the vision run."""

from vision_embeddings_evaluation.models import GemmaModel, GraniteModel, GraniteMultiModel, QwenModel


class GemmaText(GemmaModel):
    def embed_documents(self, texts):
        return self.model.encode(texts, prompt_name="Document", batch_size=4, normalize_embeddings=True)


class QwenText(QwenModel):
    def embed_documents(self, texts):
        return self.model.encode(texts, batch_size=4, normalize_embeddings=True)


class GraniteText(GraniteModel):
    def embed_documents(self, texts):
        return self.embed_images(texts)  # encode_document takes either modality


class GraniteMultiText(GraniteMultiModel):
    def embed_documents(self, texts):
        return self.embed_images(texts)


EMBEDDERS = {"gemma": GemmaText, "qwen": QwenText, "granite": GraniteText, "granite-multi": GraniteMultiText}
