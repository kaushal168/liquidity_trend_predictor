import contextlib


class ApiException(Exception):
    """
    Generic Exception
    Parameters:
        error: list Error list
    """

    code = 999

    def __init__(self, error: dict):
        with contextlib.suppress(IndexError):
            self.message = error.get("message")
            self.error_code = error.get("code", self.code)
            self.error = error


class ApiBadRequestException(ApiException):
    """
    400 Request has missing or invalid parameters and cannot be parsed.
    """

    code = 400

    def __init__(self, error):
        super(ApiBadRequestException, self).__init__(error)


class ApiForbiddenException(ApiException):
    """
    403 Indicates access to the resource is forbidden.
    Possible reasons include Access Denied, Unauthorized, Expired Token or Invalid Signature.
    """

    code = 403

    def __init__(self, error):
        super(ApiForbiddenException, self).__init__(error)


class ApiNotFoundException(ApiException):
    """
    404 The resource specified does not exist.
    """

    code = 404

    def __init__(self, error):
        super(ApiNotFoundException, self).__init__(error)


class ApiRequestThrottledException(ApiException):
    """
    429 The frequency of requests was greater than allowed.
    """

    code = 429

    def __init__(self, error):
        super(ApiRequestThrottledException, self).__init__(error)


class ApiServerException(ApiException):
    """
    500 An unexpected condition occured that prevented the server from fulfilling the request.
    """

    code = 500

    def __init__(self, error):
        super(ApiServerException, self).__init__(error)


class ApiTemporarilyUnavailableException(ApiException):
    """
    503 Temporary overloading or maintenance of the server.
    """

    code = 503

    def __init__(self, error):
        super(ApiTemporarilyUnavailableException, self).__init__(error)


def get_exception_for_code(code: int):
    return {
        400: ApiBadRequestException,
        403: ApiForbiddenException,
        429: ApiRequestThrottledException,
        500: ApiServerException,
        503: ApiTemporarilyUnavailableException
    }.get(code, ApiException)
