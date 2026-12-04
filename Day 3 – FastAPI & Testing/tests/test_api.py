from fastapi.testclient import TestClient
from main import app

client = TestClient(app)


def test_root():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"message": "welcome to sweet crumbs"}


def test_list_menu():
    response = client.get("/menu/item/")
    assert response.status_code == 200
    assert len(response.json()) >= 1


def test_read_missing_item():
    response = client.get("/menu/item/999")
    assert response.status_code == 404
    assert response.json() == {"detail": "Menu Item not found"}


def test_create_order_validation():
    bad_order = {"customer": {"name": "H"}, "items": [{"name": "Coffee", "quantity": 50}]}
    response = client.post("/orders", json=bad_order)
    assert response.status_code == 422      # name too short, quantity > 20


def test_process_time_header():
    response = client.get("/")
    assert "x-process-time" in response.headers


def test_create_and_read_db_item():
    with TestClient(app) as c:              # "with" runs the lifespan, so tables exist
        created = c.post("/db-menu/", json={"name": "Test Muffin", "price": 3.5})
        assert created.status_code == 201
        item_id = created.json()["id"]

        response = c.get(f"/db-menu/{item_id}")
        assert response.status_code == 200
        assert response.json()["name"] == "Test Muffin"