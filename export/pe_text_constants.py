"""The PE-Core variant the converters read and the prompts of the native parity check of its text tower."""

PE_VARIANT = 'PE-Core-L14-336'
# Mix of short, long (> 32 tokens, exercises truncation), punctuation and
# non-ASCII prompts, typical of operator curation queries.
PARITY_PROMPTS: tuple[str, ...] = (
    'a photo of a white pickup truck',
    'red sedan',
    'a person riding a bicycle at night',
    'close-up of a license plate',
    'blurry image',
    (
        'two dogs playing in the snow on a sunny winter afternoon near a frozen lake '
        'with pine trees and mountains in the background under a clear blue sky while '
        'children build a snowman and skate across the ice at dusk'
    ),
    'Stop sign!',
    'motorcycle, side view, black',
    'a crowded street market with colorful umbrellas',
    'x',
    'café storefront with a neon sign',
    'an empty parking lot',
)
