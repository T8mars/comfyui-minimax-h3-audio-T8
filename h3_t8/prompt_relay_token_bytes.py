"""Lossless offsets for verified byte-level tokenizers, never replacement decode.

Token IDs still come from the connected native H3 encoder. Fast tokenizer
character offsets cannot distinguish two tokens splitting one UTF-8 character.
"""
import json
from collections.abc import Mapping


def _backend(tokenizer):
    # Transformers slow/fast and Comfy's native FastTokenizer expose the same
    # ByteLevel codec through different objects. Never decode UTF-8 per ID.
    for name in ("backend_tokenizer", "_tokenizer", "tokenizer"):
        value = getattr(tokenizer, name, None)
        if value is not None:
            return value
    return tokenizer


def _lookup(tokenizer):
    convert = getattr(tokenizer, "convert_ids_to_tokens", None)
    if callable(convert):
        return convert
    return getattr(_backend(tokenizer), "id_to_token", None)


def byte_decoder(tokenizer):
    legacy = getattr(tokenizer, "byte_decoder", None)
    if isinstance(legacy, Mapping) and legacy:
        return legacy
    backend = _backend(tokenizer)
    decoder = getattr(backend, "decoder", None)
    if decoder is None and backend is getattr(tokenizer, "tokenizer", None):
        # tokenizers with a distinct compiled view keep the decoder on the builder.
        decoder = getattr(getattr(tokenizer, "_builder", None), "decoder", None)
    if decoder is None:
        raise ValueError("Tokenizer has neither a byte decoder nor a verified ByteLevel backend")
    try:
        state = json.loads(decoder.__getstate__())
    except (TypeError, ValueError, AttributeError) as error:
        raise ValueError("Cannot inspect tokenizer byte decoder") from error
    if not isinstance(state, dict) or state.get("type") != "ByteLevel":
        raise ValueError("Prompt Relay requires lossless ByteLevel decoding; other decoder types are unsupported")
    # GPT/Qwen ByteLevel bijection. No Unicode normalization or UTF-8 replacement.
    preserved = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    characters = list(preserved)
    extra = 0
    for value in range(256):
        if value not in preserved:
            preserved.append(value)
            characters.append(256 + extra)
            extra += 1
    return dict(zip(map(chr, characters), preserved))


def supports_byte_tokens(tokenizer):
    if not callable(_lookup(tokenizer)):
        return False
    try:
        byte_decoder(tokenizer)
        return True
    except ValueError:
        return False


def token_byte_offsets(prompt, token_ids, tokenizer):
    decoder = byte_decoder(tokenizer)
    lookup = _lookup(tokenizer)
    if not callable(lookup):
        raise ValueError("Prompt Relay needs a reversible tokenizer ID lookup")
    added = getattr(tokenizer, "added_tokens_decoder", None)
    if added is None:
        backend = _backend(tokenizer)
        get_added = getattr(backend, "get_added_tokens_decoder", None)
        added = get_added() if callable(get_added) else getattr(backend, "added_tokens", {})
    decoded, offsets = bytearray(), []
    for token_id in token_ids:
        token_id = int(token_id)
        token = lookup(token_id)
        if not isinstance(token, str) or not token:
            raise RuntimeError(f"Prompt Relay invalid token representation for ID {token_id}")
        special = added.get(token_id) if isinstance(added, Mapping) else None
        if special is not None:
            content = getattr(special, "content", str(special))
            if content != token:
                raise RuntimeError("Prompt Relay added-token content does not match its ID")
            piece = token.encode("utf-8")
        else:
            try:
                piece = bytes(decoder[character] for character in token)
            except (KeyError, TypeError, ValueError) as error:
                raise RuntimeError(f"Prompt Relay could not reconstruct byte offsets for token {token!r}") from error
        start = len(decoded)
        decoded.extend(piece)
        offsets.append((start, len(decoded)))
    if bytes(decoded) != prompt.encode("utf-8"):
        raise RuntimeError("Prompt Relay tokenizer byte reconstruction does not match the compiled prompt")
    return offsets
