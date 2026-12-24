"""
Library functions that evaluate text as Python (audit finding S1).

The AST policy sees the model's own code, but sympy.lambdify and DataFrame.query compile text given to them, with the
real builtins and with '@' access to module attributes. Both the static policy and the guards in the child refuse it.
"""

from __future__ import annotations

import pytest

from tribos.agentic.sandbox import policy, runner

LAMBDIFY_ESCAPE = "getattr(getattr(x,'_'+'_class_'+'_'),'_'+'_name_'+'_')"
QUERY_ESCAPE = "a == 1 and @pd.io.common.os.path.isfile('pyproject.toml')"


@pytest.mark.parametrize("code", [
    f'import sympy as sp\nx = sp.Symbol("x")\nsp.lambdify(x, "{LAMBDIFY_ESCAPE}")',
    f'from sympy import lambdify\nlambdify("x", expr="{LAMBDIFY_ESCAPE}")',
    'import sympy as sp\nsp.lambdify("x", ["x", "open(x)"])',
    'import sympy as sp\nsp.lambdify("x", "get" + "attr(x, y)")',
    'import sympy as sp\nsp.lambdify("x", f"{1}+x")',
    'import sympy as sp\nsp.lambdify("x", "{}".format("open(x)"))',
    f'import pandas as pd\ndf = pd.DataFrame({{"a": [1]}})\ndf.query("{QUERY_ESCAPE}", engine="python")',
    f'import pandas as pd\ndf = pd.DataFrame({{"a": [1]}})\ndf.query(expr="{QUERY_ESCAPE}")',
    'import pandas as pd\nlimit = 1\npd.DataFrame({"a": [1]}).query("a > @limit")',
    'import pandas as pd\npd.DataFrame({"a": ["x"]}).query("a.str.contains(\'x\')", engine="python")',
    'import pandas as pd\npd.DataFrame({"a": [1]}).eval("a + 1")',
    'import pandas as pd\npd.eval("1 + 1")',
    'from pandas.core.computation.expr import Expr',
    'import pandas as pd\npd.core.computation.expr.Expr("1")',
])
def test_the_policy_refuses_text_that_a_library_would_run(code: str) -> None:
    assert policy.check_code(code)


@pytest.mark.parametrize("code", [
    'import sympy as sp\nx = sp.Symbol("x")\nf = sp.lambdify(x, x**2, "numpy")',
    'import sympy as sp\nx = sp.Symbol("x")\nf = sp.lambdify(x, sp.sympify("x**2"))',
    'import pandas as pd\nd = pd.DataFrame({"a": [1], "my col": [2]}).query("a > 0 and `my col` == 2")',
])
def test_the_policy_keeps_the_ordinary_uses(code: str) -> None:
    assert policy.check_code(code) == []


ESCAPES = {
    # The text is computed, so the static policy cannot see it.
    "lambdify_text": (f"""
import sympy as sp
parts = [{LAMBDIFY_ESCAPE!r}]
got = sp.lambdify(sp.Symbol('x'), parts[0])(1)
""", "not text"),
    "lambdify_text_through_the_module": ("""
from sympy.utilities.lambdify import lambdify
parts = ['open(x)']
got = lambdify('x', [parts[0]])(1)
""", "not text"),
    # A Symbol's name is pasted into the generated source like text.
    "lambdify_symbol_name": (f"""
import sympy as sp
x = sp.Symbol('x')
got = sp.lambdify(x, sp.Symbol({LAMBDIFY_ESCAPE!r}))(1)
""", "not available"),
    "lambdify_builtins_module": ("""
import sympy as sp
x = sp.Symbol('x')
got = sp.lambdify(x, sp.Symbol("builtins.getattr(x, '_'+'_class_'+'_')"))(1)
""", "not available"),
    "lambdify_attribute_chain": ("""
import sympy as sp
x = sp.Symbol('x')
got = sp.lambdify(x, sp.Symbol("numpy.f2py.os.sep"), 'numpy')(1)
""", "f2py"),
    "lambdify_function_name": ("""
import sympy as sp
x, y = sp.symbols('x y')
got = sp.lambdify((x, y), sp.Function('getattr')(x, y))(1, '_' + '_class_' + '_')
""", "not available"),
    "ast_parser": ("""
from sympy.parsing.ast_parser import parse_expr
got = parse_expr("sin.os", {})
""", "'os'"),
    "generator_frame": ("""
import sympy as sp
got = sp.sympify("(i for i in [1]).gi_frame")
""", "gi_frame"),
    "mpmath_identify": ("""
import mpmath
got = mpmath.identify(0.5, ["getattr(pi, '_'+'_class_'+'_')"])
""", "not available"),
    "query_at_call": (f"""
import pandas as pd
parts = {{'expr': {QUERY_ESCAPE!r}, 'engine': 'python'}}
got = len(pd.DataFrame({{'a': [1]}}).query(**parts))
""", "function calls"),
    "query_at_attribute": ("""
import pandas as pd
parts = {'expr': "a == @pd.io.common.os.sep", 'engine': 'python'}
got = len(pd.DataFrame({'a': [1]}).query(**parts))
""", "attributes"),
    "query_plain_at_name": ("""
import pandas as pd
limit = 0
parts = {'expr': "a > @limit"}
got = len(pd.DataFrame({'a': [1]}).query(**parts))
""", "'@' names"),
    "query_attribute": ("""
import pandas as pd
parts = {'expr': "a.size == 1", 'engine': 'python'}
got = len(pd.DataFrame({'a': [1]}).query(**parts))
""", "attributes"),
    "query_method_call": ("""
import pandas as pd
parts = {'expr': "a.to_numpy() == 1", 'engine': 'python'}
got = len(pd.DataFrame({'a': [1]}).query(**parts))
""", "function calls"),
}


@pytest.mark.parametrize("name", sorted(ESCAPES))
def test_the_child_refuses_what_the_policy_cannot_see(name: str) -> None:
    code, reason = ESCAPES[name]
    assert policy.check_code(code) == []  # the runtime guard is what stops it
    report = runner.run_code(code + "\nresult = 'escaped ' + repr(got)\n", timeout_s=60)
    assert report["status"] == "error", report
    assert "escaped" not in str(report["result"]) and reason in report["error"]


def test_the_ordinary_uses_still_run() -> None:
    report = runner.run_code("""
import mpmath
import numpy as np
import pandas as pd
import sympy as sp

x, k, n = sp.symbols('x k n')
square = sp.lambdify(x, [x**2, sp.sin(x)], 'numpy')(np.array([0.0, 2.0]))
total = sp.lambdify(n, sp.Sum(k, (k, 1, n)))(4)
special = sp.lambdify(x, sp.erf(x) + sp.gamma(x + 1), 'scipy')(0.0)
exact = sp.lambdify(x, sp.sqrt(x), 'mpmath')(4)
matrix = sp.lambdify(x, sp.Matrix([[x, 1], [0, x]]))(3)
root = sp.nsolve(x**2 - 2, x, 1)
parsed = sp.sympify('x**2 + sin(0)')
df = pd.DataFrame({'a': [1, 2, 3], 'my col': [3, 2, 1], 's': ['u', 'v', 'u']})
rows = df.query("a > 1 and `my col` in [1, 2] and s == 'u'")
result = [float(square[0][1]), int(total), float(special), float(exact), int(matrix[0][0]), round(float(root), 6),
          str(parsed), len(rows), mpmath.identify(0.5)]
""", timeout_s=90)
    assert report["status"] == "ok", report["error"]
    assert report["result"] == [4.0, 10, 1.0, 2.0, 3, 1.414214, "x**2", 1, "(1/2)"]
