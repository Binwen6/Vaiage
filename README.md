# This is a code repo for *Vaiage: A Multi-Agent Solution to Personalized Travel Planning*

*This project has been connected to the OrcaRouter service. [Promotion link](https://www.orcarouter.ai/ref/ref_bffe8b09f34c9bb2369b)*

![poster](Vaiage.svg "poster")

## Overview

Vaiage is an AI-powered travel planning application designed to help users create personalized and optimized travel itineraries. It assists with everything from initial preference gathering to detailed daily plans, including attraction recommendations, route optimization, budget estimation, and car rental advice.

## Features

- **Conversational AI Chatbot**: Collects user travel preferences (destination, duration, budget, interests, etc.) through an interactive chat.
- **Personalized Attraction Recommendations**: Leverages AI to suggest points of interest tailored to user preferences, considering factors like weather, ratings, and price levels.
- **Dynamic Itinerary Planning**: Generates optimized daily travel plans, distributing selected attractions efficiently across the trip duration.
- **Route Optimization**: Calculates optimal travel routes between planned attractions to minimize travel time.
- **Weather Integration**: Fetches weather forecasts and incorporates this information into travel planning and recommendations.
- **Car Rental Assistance**: Provides AI-driven advice on whether a car rental is beneficial and can search for car rental options.
- **Budget Estimation**: Estimates the overall trip budget, breaking down costs for accommodation, food, transport, attractions, and potential car rental/fuel expenses.
- **Map Data Generation**: Prepares data for visualizing attractions and routes on a map interface.

## Tech Stack

- **Core Language**: Python
- **AI & LLMs**: Langchain, OpenAI API (GPT-4o, GPT-3.5-turbo)
- **Mapping & Geolocation**: Google Maps Platform APIs (Geocoding, Places, Directions, Distance Matrix)
- **Car Rentals**: RapidAPI (Booking.com API endpoint)
- **Weather**: Open-Meteo API
- **Fuel Prices**: Custom local data source (`data/global_fuel_prices.json`) and OpenAI for country/price estimation.
- **Networking**: `http.client` (for car rental API), `requests` (for weather API)
- **Route Optimization**: `networkx` (for TSP solving)

## Quick start

Use Python 3.11 (the version targeted by CI). Run these commands from the repository root.

```bash
git clone https://github.com/Binwen6/Vaiage.git
cd Vaiage
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cp .env.example .env
```

On Windows, activate with `.venv\Scripts\activate` and copy the template with `copy .env.example .env`.

Edit `.env` before launching:

| Variable | Purpose |
|---|---|
| OPENAI_API_KEY | Required for language-model agents |
| MAPS_API_KEY | Required for Google Maps geocoding, places and directions |
| RAPIDAPI_KEY | Optional for live rentals; otherwise mock data is used |
| FLASK_SECRET_KEY | Set a randomly generated value for local sessions |

OpenAI and Google Maps may incur charges. Enable the relevant Maps APIs and restrict credentials appropriately. Some photo URLs currently expose the Maps key to the browser; use a restricted development key and do not deploy this prototype publicly without addressing that limitation.

```bash
python main.py
```

Open http://127.0.0.1:8000 in a browser. For example, request a three-day Paris trip with a budget and interests, review suggested attractions, select preferred places and continue through itinerary planning. Recommendations and costs are estimates, not bookings.

## Architecture

- `main.py`: Flask web interface and session endpoints.
- `workflows/travel_graph.py`: orchestration and state transitions.
- `agents/`: preference collection, information retrieval, recommendation, strategy, rental communication and route optimization.
- `services/`: maps, weather, rental and fuel-price adapters.
- `frontend/`: browser interface.

## Development and tests

```bash
python -m pytest -q tests
```

The automated suite exercises local formatting, weather response conversion, route calculations and numeric parsing without paid API calls. Live provider integration and the full browser workflow require separate manual validation with credentials.

This is a research prototype, not a production-ready service. Session state is process-local, provider availability varies, and generated itineraries need independent verification.

See [CONTRIBUTING.md](CONTRIBUTING.md) and [ROADMAP.md](ROADMAP.md).

## License

Source code is available under the [MIT License](LICENSE). Third-party services and materials remain subject to their respective terms.
