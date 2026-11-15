from requests.models import Response
from base.api_client import ApiClient
import pickle


def get_errors(response):
    resp = Response()
    resp.encoding = "ascii"
    _dict = {"response": response}
    resp._content = pickle.dumps(_dict)
    return ApiClient._get_error_from_response(response=resp)
