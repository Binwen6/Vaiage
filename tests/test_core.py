import pytest
from agents.information_agent import format_distance, format_duration
from agents.route_agent import RouteAgent
from services.weather_api import WeatherService
from utils import extract_number, extract_price


@pytest.mark.parametrize("text,expected", [
    ("Price is $3.45 per gallon", 3.45),
    ("3,456.78", 3456.78),
    ("4,25", 4.25),
    ("no price", None),
])
def test_extract_number(text, expected):
    assert extract_number(text) == expected


def test_extract_price():
    assert extract_price("USD $12.50") == 12.5


@pytest.mark.parametrize("seconds,expected", [
    (None, "N/A"), (45, "45 sec"), (60, "1 min"),
    (3660, "1 hour 1 min"),
])
def test_format_duration(seconds, expected):
    assert format_duration(seconds) == expected


def test_format_distance():
    assert format_distance(None) == "N/A"
    assert format_distance(1609.34) == "1.6 km / 1.0 miles"


def test_route_distance():
    agent = RouteAgent.__new__(RouteAgent)
    agent.distances_cache = {}
    a = {"id": "a", "location": {"lat": 0, "lng": 0}}
    b = {"id": "b", "location": {"lat": 0, "lng": 1}}
    distance = agent._calculate_distance(a, b)
    assert distance == pytest.approx(111.195, rel=0.001)
    assert agent._calculate_distance(a, b) == distance


def test_shortest_route():
    agent = RouteAgent.__new__(RouteAgent)
    result = agent._solve_tsp_brute_force(["a", "b", "c"], [[0, 1, 10], [1, 0, 2], [10, 2, 0]])
    assert result in (["a", "b", "c"], ["c", "b", "a"])


def test_weather_formatting():
    service = WeatherService.__new__(WeatherService)
    result = service._format_weather_data({"daily": {
        "time": ["2026-01-01"],
        "temperature_2m_max": [20],
        "temperature_2m_min": [10],
        "precipitation_sum": [2],
        "wind_speed_10m_max": [5],
    }})
    assert result == [{
        "date": "2026-01-01", "max_temp": "20 °C",
        "min_temp": "10 °C", "precipitation": "2 mm",
        "wind_speed": "5 km/h", "precipitation_probability": None,
        "uv_index": None,
    }]
