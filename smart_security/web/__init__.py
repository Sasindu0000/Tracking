"""Web pages and JSON APIs - one module per area of the app.

Flask's "large application as a package" pattern: every module here adds its routes to the
one Flask object, smart_security.app.app, and takes the helpers it needs from that module.
smart_security/app.py imports this package on its LAST line, when everything they need exists.
URLs and endpoint names (url_for("events"), ...) are the same as before the split.

  account    login, logout, own profile, theme
  dashboard  admin and user dashboards
  cameras    cameras, live view, ROI, IN/OUT lines and counts
  events     events, event videos, stored uploads, data retention
  access     Access History, Cross-Camera, Global Person Tracking
  people     people, users, saved clothing profiles, walk / view recording
  settings   System Settings switches (detection, tracking, ESP32, alarm)
  ai         AI Assistant
"""
from smart_security.web import access, account, ai, cameras, dashboard, events, invites, people, settings  # noqa: F401
