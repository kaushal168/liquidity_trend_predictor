import pprint

#This class encapsulates the data returned by an api request
class ApiResponse:
    def __init__(
            self,
            payload=None,
            status=None,
            reason=None,
            errors=None,
            pagination=None,
            headers=None,
            **kwargs
    ) -> None:
        self.payload = payload or kwargs
        self.errors = errors
        self.pagination = pagination or self.payload.get("Paging")
        self.headers = headers
        self.status = status
        self.reason = reason
        if kwargs != self.payload:
            self.kwargs = kwargs
    
    def __str__(self):
        return pprint.pformat(self.__dict__)