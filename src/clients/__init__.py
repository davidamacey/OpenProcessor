"""
Client modules for external services.

Import from the submodule (``src.clients.model_client``, ``src.clients.task_queue``, ...). The package
imports nothing, so a light submodule such as ``src.clients.task_queue`` loads without the Triton
clients (and torch with them) that the job runtime's worker children must not carry.
"""
