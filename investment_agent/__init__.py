
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Multi-Agent Investment Recommender System

A production-grade, multi-agent AI system that analyzes financial markets
to provide investment recommendations using the Committee of Experts architecture.
"""

from .agent import root_agent, investment_advisor_agent
from .config import config

__version__ = "1.0.0"
__all__ = ["root_agent", "investment_advisor_agent", "config"]
