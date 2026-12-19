"""Loopback test server with room for concurrent Director ES module imports."""
from http.server import ThreadingHTTPServer


class DirectorStaticServer(ThreadingHTTPServer):
    # A small default backlog can drop a module request before Chromium starts
    # the UI. Scope this to our own test servers, never patch the stdlib class.
    request_queue_size = 64
