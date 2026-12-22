import os

from . import config


class AzureStore:
    """All Azure Blob Storage operations. The SAS token never leaves this class."""

    def __init__(self):
        from azure.core.exceptions import ResourceExistsError
        from azure.storage.blob import BlobServiceClient

        service = BlobServiceClient(
            f"https://{config.AZURE_ACCOUNT}.blob.core.windows.net",
            credential=os.environ["SAS_TOKEN"].lstrip("?"),
        )
        self.container = service.get_container_client(config.AZURE_CONTAINER)
        try:
            self.container.create_container()
        except ResourceExistsError:
            pass

    def upload(self, blob_name: str, data: bytes) -> str:
        """Upload a PNG and return its URL without the SAS query string."""
        from azure.storage.blob import ContentSettings

        blob = self.container.get_blob_client(blob_name)
        blob.upload_blob(data, overwrite=True, content_settings=ContentSettings(content_type="image/png"))
        return blob.url.split("?")[0]

    def download(self, blob_name: str) -> bytes:
        return self.container.download_blob(blob_name).readall()

    def count(self, folder: str) -> int:
        # hierarchical-namespace accounts also list the directories, so count images only
        return sum(b.name.endswith(".png") for b in self.container.list_blobs(name_starts_with=f"{folder}/"))
