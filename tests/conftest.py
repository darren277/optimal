""""""
import pytest
from chalice.config import Config
from chalice.local import LocalGateway

import os
os.environ['QUEUE_NAME'] = 'test-input-queue'
os.environ['OUTPUT_QUEUE_NAME'] = 'test-output-queue'
os.environ.setdefault('AWS_DEFAULT_REGION', 'us-east-1')
# Solve /optimize requests in-process instead of invoking the solver Lambda.
os.environ['OPTIMIZE_INVOKE_MODE'] = 'inprocess'

from app import app


@pytest.fixture
def client():
    config = Config.create()
    return LocalGateway(app, config)
