"""Prompt ensembles for zero-shot VLM classification. The first prompt of each class is the
"single prompt" baseline; the full list is averaged in embedding space (prompt ensembling)."""

PROMPTS = {
    "weather": {
        "clear": [
            "a dashcam photo taken in clear weather",
            "a road scene under a clear sky",
            "a dashcam image on a clear day with no clouds",
            "a dashcam photo taken at night in clear weather",
            "driving on a dry road in clear weather",
        ],
        "overcast": [
            "a dashcam photo taken on an overcast day",
            "a road scene under a grey, completely cloudy sky",
            "a dashcam image with a dull, overcast sky",
            "driving under thick grey clouds",
        ],
        "partly cloudy": [
            "a dashcam photo taken on a partly cloudy day",
            "a road scene with scattered clouds and blue sky",
            "a dashcam image with some clouds in a blue sky",
            "driving under a partly cloudy sky",
        ],
        "rainy": [
            "a dashcam photo taken in the rain",
            "a road scene in rainy weather with a wet road",
            "a dashcam image with raindrops on the windshield",
            "driving in heavy rain",
            "a dashcam photo taken on a rainy night with reflections on the wet road",
        ],
        "snowy": [
            "a dashcam photo taken in snow",
            "a snowy road scene",
            "a dashcam image of a road covered with snow",
            "driving in a snowstorm",
            "a winter road with snow on the sides",
        ],
        "foggy": [
            "a dashcam photo taken in fog",
            "a road scene in heavy fog",
            "a dashcam image of a misty, foggy road with low visibility",
            "driving through dense fog",
        ],
    },
    "scene": {
        "city street": [
            "a dashcam photo of a city street",
            "driving on a busy downtown street with tall buildings",
            "an urban road with traffic lights and shops",
            "a dashcam image of a street in the city center",
        ],
        "highway": [
            "a dashcam photo of a highway",
            "driving on a multi-lane freeway",
            "a dashcam image of an interstate highway",
            "a fast road with highway signs and guardrails",
        ],
        "residential": [
            "a dashcam photo of a residential street",
            "driving through a quiet neighborhood with houses",
            "a suburban street with homes and trees",
            "a dashcam image of a residential area",
        ],
        "parking lot": [
            "a dashcam photo of a parking lot",
            "driving in a parking lot full of parked cars",
            "a dashcam image of a parking garage",
            "a car park with parking spaces",
        ],
        "tunnel": [
            "a dashcam photo inside a tunnel",
            "driving through a road tunnel",
            "a dashcam image of a tunnel with lights on the walls",
            "the inside of a highway tunnel",
        ],
        "gas stations": [
            "a dashcam photo at a gas station",
            "a car at a gas station with fuel pumps",
            "a dashcam image of a petrol station",
            "driving into a gas station",
        ],
    },
    "timeofday": {
        "daytime": [
            "a dashcam photo taken during the day",
            "a road scene in daylight",
            "a dashcam image taken in the daytime",
            "driving at noon in bright daylight",
        ],
        "night": [
            "a dashcam photo taken at night",
            "a dark road scene at night with headlights and street lights",
            "a dashcam image taken at nighttime",
            "driving in the dark at night",
        ],
        "dawn/dusk": [
            "a dashcam photo taken at dusk",
            "a dashcam photo taken at dawn",
            "a road scene at sunset",
            "a road scene at twilight",
            "driving at sunrise with a low sun",
        ],
    },
}
