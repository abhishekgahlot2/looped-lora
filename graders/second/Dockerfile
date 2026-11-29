# Grading image for the 9B hard tests: the primary grader (v2) and the second graders, with pinned versions.
# Everything is fetched at build time; grading runs offline.
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates sudo && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir uv==0.9.5 absl-py==2.3.1 langdetect==1.0.9 nltk==3.9.2 immutabledict==4.2.2 emoji==2.15.0 syllapy==0.8.0 \
    sympy==1.13.1 numpy==2.2.5 "math-verify[antlr4_13_2]==0.9.0"
# IFBench at the pinned commit; its import fetches the nltk data, copied to a system path every user searches
RUN git clone https://github.com/allenai/IFBench.git /ifbench && cd /ifbench && git checkout 488918665d53f867fa908a293769ec6e71e74aec \
    && python -c 'import ifbench, evaluation_lib' && cp -r /root/nltk_data /usr/local/share/nltk_data
# LiveCodeBench runner at the pinned commit, python 3.11 as its README says
RUN git clone https://github.com/LiveCodeBench/LiveCodeBench.git /lcb && cd /lcb && git checkout 28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24
RUN uv python install 3.11 && uv venv -p 3.11 /venv311 && uv pip install -p /venv311 numpy==2.2.5 pandas==2.2.3 tqdm==4.67.1 \
    scipy==1.15.2 networkx==3.4.2 sympy==1.13.1 && chmod -R a+rX /root /ifbench /lcb /venv311 /usr/local/share/nltk_data
RUN useradd -m -u 1500 grader && git config --system --add safe.directory '*'  # graders check the pinned commits as user grader
