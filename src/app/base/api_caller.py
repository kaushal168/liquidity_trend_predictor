"""
functions to call api endpoints, optionally with args passed
"""
import os, sys

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(CURRENT_DIR))
import time
from base.api_client import ApiClient
from base.data_importer import DataImporter


class ApiCaller(ApiClient):
    DEBUG = False
    
    def __init__(self, api_name: str, payload: str):
        super().__init__(api_name=api_name)
        self.api_response_data = {}
        self.payload = payload
        if self.DEBUG:
            print(payload)
    
    def make_call(self) -> dict:
        """
        makes an api-trigger call, which includes
            * pre-processing to create request,
            * calling api server with request,
            * parsing/processing response

        Returns:
            dict: result summary of trigger call
        """
        tic = time.perf_counter()
        data_importer = DataImporter(
            api_name = self.api_name,
            payload = self.payload,
            credentials = self.credentials,
            endpoint = self.endpoint,
        )
        _imported_data = data_importer.execute_import()
        toc = time.perf_counter()
        print(f"Call executed in {toc-tic:0.4f} seconds")
        return _imported_data