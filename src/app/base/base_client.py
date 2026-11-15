class BaseClient:
    scheme = "https://"

    def __init__(self, credentials=None, endpoint=None):
        self.credentials = credentials
        self.endpoint = self.credentials.base_url