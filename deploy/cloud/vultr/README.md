# Vultr

`vendor-data.yaml` is the generated cloud-init document (`scripts/release/render_cloud_init.py`), identical to `../user-data.yaml`. Vultr's marketplace takes a cloud-init vendor-data script or a snapshot; the imageless vendor-data route keeps the image small and builds engines on the plan's own GPU at first boot, which the vendor's guidance prefers.

- Deploy by hand today: choose a Cloud GPU plan with an Ubuntu 24.04 image that carries the NVIDIA driver (first boot does not install the driver), and paste `vendor-data.yaml` into the user data field of the deploy form.
- A marketplace submission is an owner step (seller registration, question 9). Whether a marketplace app may target GPU plans is unconfirmed until Vultr's vendor documentation or support says so; the listing is held until then (deployment plan, section 10.2).
