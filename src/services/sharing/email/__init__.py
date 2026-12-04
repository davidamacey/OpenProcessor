"""Email of sharing (chapter 15, lane L-EM): the outbox a writer fills, the one-minute tick that sends it, the
words of each kind, the preferences and the unsubscribe that every mail carries.

* :mod:`~src.services.sharing.email.outbox`: ``enqueue``, the one call a lane makes in its own transaction.
* :mod:`~src.services.sharing.email.compose`: the message of a kind (words, counts and a link: no picture, file
  name, place, person's name or comment text).
* :mod:`~src.services.sharing.email.send`: the ``smtplib`` sender.
* :mod:`~src.services.sharing.email.prefs`: a person's choices and the unsubscribe token.
"""
