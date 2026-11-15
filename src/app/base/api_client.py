import json
import time
import requests
from dotenv import load_dotenv
from base.base_client import BaseClient
from base.api_response import ApiResponse
from base.exceptions import get_exception_for_code
from utils.logger import get_logger


class ApiClient(BaseClient):
    __DEV__ = False
    
    def __init__(self, *, credentials=None, api_name=None, endpoint=None):
        super().__init__(credentials, endpoint)
        load_dotenv()
        self.log = get_logger(__file__)
        self.api_name = api_name

    @property
    def headers(self):
        return {
            "Accept": "application/json",
            "API-Key": self.credentials.api_key,
            "content-type": "application/json",
        }
        
    def execute_request(
        self, path:str, data: dict = None, params: dict = None, headers: dict = None
    ) -> ApiResponse:
        """
        Create and execute request for given data and params
        Args:
            path (str): path to specify location on endpoint
            data (dict, optional): for POST requests. Defaults to None.
            params (dict, optional): request params. Defaults to None.
            headers (dict, optional): request header. Defaults to None.

        Returns:
            ApiResponse: response received from API server
        """
        request = self._request(path=path, data=data, params=params, headers=headers)
        session = requests.Session()
        api_response = self._execute(request=request, session=session)
        session.close()
        return api_response
    
    def _request(
        self, path:str, *, data: dict = None, params: dict = None, headers: dict = None
    ) -> requests.Request:
        """
        create and return an API-request
        Args:
            path (str): path to specify location on endpoint
            data (dict, optional): for POST requests. Defaults to None.
            params (dict, optional): request params. Defaults to None.
            headers (dict, optional): request header. Defaults to None.

        Returns:
            requests.Request: fully-formed API request
        """
        if params is None:
            params = {}
        if data is None:
            data = {}
        self.method = params.pop("method", data.pop("method", "GET"))
        _url = f"{self.scheme}{self.endpoint}{path}"
        print(f"URL={_url}")
        if self.method == "POST":
            print(data)
        return requests.Request(
            self.method,
            _url,
            params=params,
            data = json.dumps(data)
            if data and self.method in ("POST", "PUT", "PATCH")
            else None,
            headers = headers or self.headers,
        )
    
    def _execute(
        self, request: requests.Request, session: requests.Session
    ) -> ApiResponse:
        """
        execute API request and return response
        Args:
            request (requests.Request): fully-formed request for Api Server
            session (requests.Session): session in which api-request executes

        Returns:
            ApiResponse: response received from API server
        """
        req = request.prepare()
        resp = session.send(req)
        _retries_left = 2 if self.__DEV__ else 30
        while resp.status_code == 429 and _retries_left > 0:
            print(
                f"Received 429 (TooManyRequestsException). Retrying in 5s... {_retries_left} retries left."
            )
            time.sleep(5)
            _retries_left -= 1
            resp = session.send(req)
        return self._check_response(resp)
    
    def _check_response(self, res: requests.Response) -> ApiResponse:
        """
        check response returned from api, cast to defind ApiResponse class

        Args:
            res (requests.Response)

        Returns:
            ApiResponse
        """
        if error := self._get_error_from_response(res):
            self._handle_exception(error=error)
        return ApiResponse(
            **res.json(strict=False), headers = res.headers, status_code = res.status_code
        )
    
    @staticmethod
    def _get_error_from_response(response: requests.Response) -> dict:
        """
        get error as a dict for given response
        Args:
            response (requests.Response): response from Api Server

        Returns:
            dict
        """
        if response.ok:
            return {}
        resp_dict = response.json(strict=False)
        return {
            "code": resp_dict.get("status", None),
            "title": resp_dict.get("title", None),
            "detail": resp_dict.get("detail", None),
        }
    
    def _handle_exception(self, error: dict) -> None:
        """
        handle exceptions at api-response level

        Args:
            error (dict)
        """
        if _is_only_emit_warning := self._is_emit_warning(error=error):
            print(f"WARNING! Exception caught: {error}")
        else:
            exception = get_exception_for_code(error.get("code"))
            raise exception(error)
        
    @staticmethod
    def _is_emit_warning(error: dict) -> bool:
        """
        check if a warning should be emitted (instead of raising an exception)
        only show warnings (and suppress errors thrown) if: * (add errors to be ignored)
        Args:
            error (dict): error from response

        Returns:
            bool:
        """
        return error.get("code") != 429