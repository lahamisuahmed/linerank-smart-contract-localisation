"""Line representation computed on CPU from Solidity source: abstracted tokens of the line, of its neighbourhood and of
its enclosing function header, plus structural features (loop and function membership, order relative to external
calls inside the same function, state-variable writes, compiler era)."""
import re
import numpy as np

KEEP = set("""
call value send transfer delegatecall callcode staticcall gas balance msg sender origin tx block timestamp now number
blockhash difficulty coinbase gaslimit keccak256 sha3 sha256 ecrecover selfdestruct suicide require assert revert throw
if else for while do return returns modifier onlyowner owner public external internal private payable view pure constant
function constructor mapping uint uint256 uint8 int address bool bytes bytes32 string emit event this length push
safemath add sub mul div mod unchecked approve allowance transferfrom random rand seed lottery bet now true false new
""".split())
TOKEN = re.compile(r"[A-Za-z_]\w*|\d+|==|!=|<=|>=|&&|\|\||\+\+|--|\+=|-=|\*=|/=|[{}()\[\];.,=<>+\-*/%!&|^~?:]")
EXT_CALL = re.compile(r"\.(call|send|transfer|delegatecall|callcode)\s*[\({]|\.call\.value|\.value\s*\(")
STATE_DECL = re.compile(r"^\s*(mapping\s*\(|(uint\d*|int\d*|address|bool|bytes\d*|string)\b[^;(]*;)")
ARITH = re.compile(r"(?<![+\-*/=<>!])[+\-*](?![+\-*/=])|\+=|-=|\*=|\+\+|--")
DENSE = ["in_function", "in_loop", "loop_head", "brace_depth", "rel_pos_in_function", "after_ext_call", "before_ext_call",
         "is_ext_call", "is_state_write", "is_arith", "is_require", "is_condition", "is_comment", "is_blank", "is_decl",
         "uses_timestamp", "uses_blockvars", "uses_tx_origin", "uses_msg_value", "is_return", "func_public",
         "func_payable", "func_has_modifier", "func_is_constructor", "pre08", "contract_safemath", "line_len",
         "is_function_head", "is_selfdestruct", "is_delegatecall", "is_owner_assign"]


def abstract(s):
    out = []
    for t in TOKEN.findall(s):
        tl = t.lower()
        if t[0].isdigit():
            out.append("NUM")
        elif t[0].isalpha() or t[0] == "_":
            out.append(tl if tl in KEEP else "ID")
        else:
            out.append(t)
    return out


def strip_line_comments(lines):
    """Remove comments while keeping line numbers; returns (code lines, is_comment flags)."""
    out, flags, in_block = [], [], False
    for L in lines:
        s, i, buf = L, 0, ""
        had = False
        while i < len(s):
            if in_block:
                j = s.find("*/", i)
                if j < 0:
                    i = len(s); had = True; break
                in_block = False; i = j + 2; had = True
            elif s.startswith("/*", i):
                in_block = True; i += 2; had = True
            elif s.startswith("//", i):
                had = True; break
            else:
                buf += s[i]; i += 1
        out.append(buf); flags.append(had and not buf.strip())
    return out, flags


def contract_lines(code):
    """Per-line records for one contract: dict with tokens (line, window, function head) and dense features."""
    raw = code.split("\n")
    lines, comment = strip_line_comments(raw)
    n = len(lines)
    m = re.search(r"pragma\s+solidity\s*[\^>=<~ ]*\s*0\.(\d+)", code)
    pre08 = float(int(m.group(1)) < 8) if m else 1.0
    safemath = float(bool(re.search(r"\bSafeMath\b|\.(add|sub|mul)\(", code)))
    state = set()
    depth, func_start, func_end, func_head = 0, [None] * n, [None] * n, [""] * n
    loop_depth, loops = [0] * n, []
    d_at = [0] * n
    # pass 1: brace depth, functions, loops, state variables
    cur_f, f_depth, cur_head, seen_open = None, None, "", False
    open_loops = []
    for i, L in enumerate(lines):
        d_at[i] = depth
        if depth == 1:
            if STATE_DECL.match(L):
                nm = re.findall(r"([A-Za-z_]\w*)\s*(?:=[^;]*)?;", L)
                if nm:
                    state.add(nm[-1])
        if cur_f is None and re.search(r"\b(function|constructor|modifier)\b", L):
            cur_f, f_depth, cur_head, seen_open = i, depth, L, False
        if re.search(r"\b(for|while)\s*\(", L):
            open_loops.append(depth)
        depth += L.count("{") - L.count("}")
        if cur_f is not None:
            func_start[i], func_head[i] = cur_f, cur_head
            if i > cur_f and not seen_open:
                cur_head = cur_head + " " + L            # multi-line function headers
                func_head[i] = cur_head
            seen_open = seen_open or "{" in L
            ended = (seen_open and depth <= f_depth) or (not seen_open and L.rstrip().endswith(";"))
            if ended:
                for j in range(cur_f, i + 1):
                    func_end[j] = i; func_head[j] = cur_head
                cur_f = None
        while open_loops and depth <= open_loops[-1] and "}" in L:
            open_loops.pop()
        loop_depth[i] = len(open_loops)
    for j in range(n):
        if func_start[j] is not None and func_end[j] is None:
            func_end[j] = n - 1
    # pass 2: call order inside functions
    ext = [bool(EXT_CALL.search(L)) for L in lines]
    recs = []
    for i, L in enumerate(lines):
        fs, fe = func_start[i], func_end[i]
        head = func_head[i]
        if fs is not None:
            after = any(ext[fs:i]); before = any(ext[i + 1:fe + 1])
            rel = (i - fs) / max(fe - fs, 1)
        else:
            after = before = False; rel = 0.0
        lhs = re.match(r"\s*([A-Za-z_]\w*)\s*(\[[^\]]*\]\s*)*(\.\w+\s*)?(=|\+=|-=|\*=|/=|\+\+|--)(?!=)", L)
        f = dict(in_function=float(fs is not None), in_loop=float(loop_depth[i] > 0),
                 loop_head=float(bool(re.search(r"\b(for|while)\s*\(", L))), brace_depth=float(min(d_at[i], 6)),
                 rel_pos_in_function=rel, after_ext_call=float(after), before_ext_call=float(before), is_ext_call=float(ext[i]),
                 is_state_write=float(bool(lhs and lhs.group(1) in state)), is_arith=float(bool(ARITH.search(L))),
                 is_require=float(bool(re.search(r"\b(require|assert|revert)\s*\(|\bthrow\b", L))),
                 is_condition=float(bool(re.search(r"\b(if|while)\s*\(|\?", L))), is_comment=float(comment[i]),
                 is_blank=float(not L.strip()), is_decl=float(bool(STATE_DECL.match(L)) and d_at[i] == 1),
                 uses_timestamp=float(bool(re.search(r"\bnow\b|block\.timestamp", L))),
                 uses_blockvars=float(bool(re.search(r"block\.(number|blockhash|difficulty|coinbase|gaslimit)|blockhash\s*\(", L))),
                 uses_tx_origin=float("tx.origin" in L), uses_msg_value=float("msg.value" in L),
                 is_return=float(bool(re.search(r"\breturn\b", L))),
                 func_public=float(bool(re.search(r"\b(public|external)\b", head)) or (bool(head) and not re.search(r"\b(internal|private)\b", head))),
                 func_payable=float("payable" in head), func_has_modifier=float(bool(re.search(r"\bonly\w*|\bmodifier\b", head))),
                 func_is_constructor=float(bool(re.search(r"\bconstructor\b", head))), pre08=pre08, contract_safemath=safemath,
                 line_len=float(np.log1p(len(L.strip()))), is_function_head=float(fs == i),
                 is_selfdestruct=float(bool(re.search(r"\bselfdestruct\b|\bsuicide\b", L))),
                 is_delegatecall=float("delegatecall" in L), is_owner_assign=float(bool(re.search(r"\bowner\s*=", L))))
        win = " ".join(lines[max(0, i - 2):i] + lines[i + 1:i + 3])
        recs.append(dict(line=i + 1, tok=" ".join(abstract(L)), win=" ".join("W_" + t for t in abstract(win)),
                         head=" ".join("F_" + t for t in abstract(head)), dense=[f[k] for k in DENSE],
                         text=raw[i]))
    return recs
