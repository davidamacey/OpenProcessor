"""The phone app's server side (chapter 16): the change feed, its acks and resets, the view rule a phone
reads under, the marking jobs, the retention prune and the restore settle.

Spec: chapter 16 ``INTERFACE.md`` sections 4 to 6. ``view.phone_view_keys`` is the one rule of what a phone
may see; every feed line and every phone media read goes through it.
"""
