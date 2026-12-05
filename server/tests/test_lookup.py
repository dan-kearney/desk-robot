"""Finding things out (brain/lookup.py): the weather from Open-Meteo and web search through Anthropic, both faked:
no network, no key spent."""

import os
import unittest
from types import SimpleNamespace
from unittest import mock

from brain import config, lookup

FORECAST = {
    "current": {"temperature_2m": 9.4, "apparent_temperature": 6.1, "weather_code": 61, "wind_speed_10m": 14.2},
    "daily": {"time": ["2026-12-05", "2026-12-06", "2026-12-07"], "weather_code": [61, 3, 0],
              "temperature_2m_max": [10.2, 8.6, 7.0], "temperature_2m_min": [5.0, 3.4, 1.2],
              "precipitation_probability_max": [80, 20, 0], "wind_speed_10m_max": [22.0, 12.0, 8.0]},
}


class WeatherTests(unittest.TestCase):
    def setUp(self):
        p = mock.patch.object(lookup, "place", {"location": "Bideford, England", "lat": 51.0168, "lon": -4.2083,
                                                "units": "c"})
        p.start()
        self.addCleanup(p.stop)
        self.urls = []

    def fetch(self, url):
        self.urls.append(url)
        return FORECAST

    def test_now(self):
        said = lookup.weather({"when": "now"}, fetch=self.fetch)
        self.assertIn("Bideford", said)
        self.assertIn("light rain, 9°C (feels like 6°C)", said)
        self.assertIn("Today: light rain, high 10°C, low 5°C, 80% chance of rain", said)
        self.assertIn("latitude=51.02", self.urls[0])
        self.assertIn("temperature_unit=celsius", self.urls[0])

    def test_tomorrow_and_the_week(self):
        self.assertIn("Tomorrow: overcast, high 9°C", lookup.weather({"when": "tomorrow"}, fetch=self.fetch))
        week = lookup.weather({"when": "week"}, fetch=self.fetch)
        self.assertIn("Sunday: overcast", week)
        self.assertIn("Monday: clear sky", week)

    def test_fahrenheit(self):
        lookup.place["units"] = "f"
        self.assertIn("°F", lookup.weather({"when": "now"}, fetch=self.fetch))
        self.assertIn("temperature_unit=fahrenheit", self.urls[0])

    def test_no_place_set(self):
        lookup.place.update(lat=None, lon=None)
        self.assertIn("no location is set", lookup.weather({"when": "now"}, fetch=self.fetch))
        self.assertEqual(self.urls, [])

    def test_service_down(self):
        def down(url):
            raise OSError("timed out")
        self.assertIn("can't get the weather", lookup.weather({"when": "now"}, fetch=down))


def block(type_, text=""):
    return SimpleNamespace(type=type_, text=text)


class LookUpTests(unittest.TestCase):
    def test_answer_is_the_text_after_the_last_results(self):
        content = [block("text", "I'll search for that."), block("server_tool_use"), block("web_search_tool_result"),
                   block("text", "Verstappen won "), block("text", "in Las Vegas.")]
        self.assertEqual(lookup.answer_text(content), "Verstappen won in Las Vegas.")
        self.assertEqual(lookup.answer_text([block("text", "Paris.")]), "Paris.")

    def test_which_key(self):
        with mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "", "LLM_API_KEY": "k"}), \
                mock.patch.object(config, "LLM_BASE_URL", "https://api.anthropic.com/v1/"):
            self.assertEqual(lookup.key(), "k")
        with mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "", "LLM_API_KEY": "k"}), \
                mock.patch.object(config, "LLM_BASE_URL", "https://openrouter.ai/api/v1"):
            self.assertEqual(lookup.key(), "", "an OpenRouter key can't search Anthropic")

    def test_model(self):
        with mock.patch.object(config, "LOOKUP_MODEL", ""), mock.patch.object(config, "MODEL", "claude-haiku-5-5"):
            self.assertEqual(lookup.model(), "claude-haiku-5-5")
        with mock.patch.object(config, "LOOKUP_MODEL", ""), mock.patch.object(config, "MODEL", "anthropic/x"):
            self.assertEqual(lookup.model(), "claude-haiku-5-5")

    def test_without_a_key_he_says_so(self):
        with mock.patch.object(lookup, "available", return_value=False):
            self.assertIn("can't search the internet", lookup.look_up({"question": "who won?"}))

    @unittest.skipUnless(lookup.available.__module__ and __import__("importlib").util.find_spec("anthropic"),
                         "the anthropic package isn't installed")
    def test_a_search(self):
        r = SimpleNamespace(stop_reason="end_turn", usage=SimpleNamespace(input_tokens=10000,
                                                                          server_tool_use=SimpleNamespace(web_search_requests=1)),
                            content=[block("web_search_tool_result"), block("text", "Verstappen won.")])
        create = mock.Mock(return_value=r)
        with mock.patch.object(lookup, "available", return_value=True), \
                mock.patch.object(lookup, "_get_client",
                                  return_value=SimpleNamespace(messages=SimpleNamespace(create=create))), \
                mock.patch("builtins.print"):
            said = lookup.look_up({"question": "Who won the last F1 race?"})
        self.assertIn("Verstappen won.", said)
        kw = create.call_args.kwargs
        self.assertEqual(kw["tools"][0]["type"], "web_search_20250305")
        self.assertEqual(kw["messages"][0]["content"], "Who won the last F1 race?")


if __name__ == "__main__":
    unittest.main()
