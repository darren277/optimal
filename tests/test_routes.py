""""""
import json
import os

import pytest

def test_unconstrained_optimization_basic(client):
    response = client.handle_request(
        method='GET',
        path='/unconstrained_optimization?a=100&b=2',
        headers={},
        body=''
    )
    assert response['statusCode'] == 200
    data = json.loads(response['body'])
    assert 'p_star' in data
    assert 'R_star' in data
    assert isinstance(data['p_star'], int)
    assert isinstance(data['R_star'], int)


@pytest.mark.skipif(not os.environ.get('OPTIMAL_TEST_AWS'), reason='invokes the deployed scipy Lambda; set OPTIMAL_TEST_AWS=1')
def test_loading_scipy(client):
    response = client.handle_request(method='GET', path='/test_loading_scipy', headers={}, body='')
    assert response['statusCode'] == 200
    assert 'scipy_version' in json.loads(response['body'])
    assert 'success' in json.loads(response['body'])


def test_loading_pulp(client):
    response = client.handle_request(method='GET', path='/test_loading_pulp', headers={}, body='')
    assert response['statusCode'] == 200
    assert 'pulp_version' in json.loads(response['body'])
    assert 'success' in json.loads(response['body'])


def test_loading_sympy(client):
    response = client.handle_request(method='GET', path='/test_loading_sympy', headers={}, body='')
    assert response['statusCode'] == 200
    assert 'sympy_version' in json.loads(response['body'])
    assert 'success' in json.loads(response['body'])


def test_index_returns_html(client):
    response = client.handle_request(method='GET', path='/', headers={}, body='')
    assert response['statusCode'] == 200
    assert 'text/html' in response['headers']['Content-Type']
    body = response['body']
    assert '<!doctype html>' in (body.decode('utf-8') if isinstance(body, bytes) else body).lower()


def test_llm_endpoint_mocked(client, monkeypatch):
    # Patch boto3 to prevent real Lambda call
    import json
    class FakeClient:
        def invoke(self, **kwargs):
            class FakePayload:
                def read(self):
                    return json.dumps({
                        "structured_response": {
                            "description": "Test problem",
                            "classification": "Linear programming"
                        }
                    }).encode('utf-8')
            return {"Payload": FakePayload()}

    import boto3
    monkeypatch.setattr(boto3, 'client', lambda service: FakeClient())

    response = client.handle_request(
        method='GET',
        path='/llm_endpoint?problem_description=Maximize+profit+subject+to+constraints',
        headers={},
        body=''
    )
    assert response['statusCode'] == 200
    data = json.loads(response['body'])
    assert 'structured_response' in data
    assert data['structured_response']['classification'] == 'Linear programming'


# --- /optimize and /solvers (solved in-process; see conftest.py) -----------------

def _post_optimize(client, payload):
    return client.handle_request(method='POST', path='/optimize',
                                 headers={'content-type': 'application/json'}, body=json.dumps(payload))


def test_solvers_route(client):
    response = client.handle_request(method='GET', path='/solvers', headers={}, body='')
    assert response['statusCode'] == 200
    data = json.loads(response['body'])
    assert set(data['solvers']) == {'scipy_slsqp', 'scipy_trust_constr', 'scipy_lbfgsb', 'pulp_cbc', 'scip', 'graph',
                                    'roster', 'schedule'}


def test_optimize_route_hypertension(client):
    from tests.test_solvers import hypertension_payload
    for solver in ('scipy_slsqp', 'pulp_cbc'):
        response = _post_optimize(client, hypertension_payload(solver))
        assert response['statusCode'] == 200, response['body']
        data = json.loads(response['body'])
        assert data['status'] == 'optimal'
        assert abs(data['fun'] - -4105.0308) < 1e-2
        assert len(data['x']) == 8


def test_optimize_route_invalid_payload_is_400(client):
    response = _post_optimize(client, {'meta': {'solver': 'scipy_slsqp'}, 'variables': [],
                                       'objective': {'expr': 'oops('}})
    assert response['statusCode'] == 400
    data = json.loads(response['body'])
    assert data['error'] == 'Invalid payload'
    assert any('variables' in d for d in data['details'])


def test_optimize_route_nonlinear_for_pulp_is_400(client):
    payload = {'meta': {'solver': 'pulp_cbc'}, 'variables': [{'name': 'a'}, {'name': 'b'}],
               'objective': {'expr': 'a * b'}}
    response = _post_optimize(client, payload)
    assert response['statusCode'] == 400
    assert any('nonlinear' in d for d in json.loads(response['body'])['details'])


def test_optimize_route_infeasible_is_200_with_status(client):
    payload = {'meta': {'solver': 'pulp_cbc'}, 'variables': [{'name': 'a', 'lower': 0, 'upper': 1}],
               'objective': {'expr': 'a'}, 'constraints': [{'type': 'ineq', 'expr': 'a - 5'}]}
    response = _post_optimize(client, payload)
    assert response['statusCode'] == 200
    data = json.loads(response['body'])
    assert data['status'] == 'infeasible' and data['success'] is False


def test_scip_requests_go_to_their_own_lambda():
    import app as app_module
    assert app_module.solver_function_name('scip') == app_module.OPTIMIZE_SCIP_FUNCTION_NAME
    assert app_module.solver_function_name('pulp_cbc') == app_module.OPTIMIZE_FUNCTION_NAME
    assert app_module.solver_function_name('scipy_slsqp') == app_module.OPTIMIZE_FUNCTION_NAME


def test_optimize_route_scip_minlp(client):
    pytest.importorskip('pyscipopt')
    payload = {'meta': {'solver': 'scip', 'sense': 'maximize'},
               'variables': [{'name': 'a', 'type': 'integer', 'lower': 0, 'upper': 10}],
               'objective': {'expr': '6*a - a**2'}}
    response = _post_optimize(client, payload)
    assert response['statusCode'] == 200, response['body']
    data = json.loads(response['body'])
    assert data['status'] == 'optimal' and data['variables']['a'] == 3.0 and data['fun'] == 9.0


def test_optimize_route_graph(client):
    payload = {'meta': {'solver': 'graph'}, 'graph': {'directed': False, 'edges': [['a', 'b', 2], ['b', 'c', 2], ['a', 'c', 5]]},
               'source': 'a', 'target': 'c'}
    response = _post_optimize(client, payload)
    assert response['statusCode'] == 200, response['body']
    data = json.loads(response['body'])
    assert data['status'] == 'optimal' and data['fun'] == 4 and data['path'] == ['a', 'b', 'c']
    bad = _post_optimize(client, {'meta': {'solver': 'graph'}, 'graph': {'edges': [['a', 'b', 1]]}, 'source': 'z'})
    assert bad['statusCode'] == 400 and 'not a node' in bad['body']


def test_graph_requests_use_the_main_solver_lambda():
    import app as app_module
    assert app_module.solver_function_name('graph') == app_module.OPTIMIZE_FUNCTION_NAME


def test_optimize_route_roster(client):
    pytest.importorskip('ortools')
    payload = {'meta': {'solver': 'roster'}, 'days': 3, 'shifts': ['am', 'pm'], 'staff': ['a', 'b', 'c'],
               'coverage': {'am': 1, 'pm': 1}, 'rules': {'forbidden_sequences': [['pm', 'am']]}}
    response = _post_optimize(client, payload)
    assert response['statusCode'] == 200, response['body']
    data = json.loads(response['body'])
    assert data['status'] == 'optimal' and all(c['met'] for c in data['coverage'])
    bad = _post_optimize(client, {**payload, 'staff': [{'id': 'a', 'unavailable': ['xmas']}]})
    assert bad['statusCode'] == 400 and 'not a day or a shift' in bad['body']
