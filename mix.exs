defmodule Einops.MixProject do
  use Mix.Project

  @version "0.1.0"
  @source_url "https://github.com/woncoh1/einops-nx"

  @spec project() :: keyword()
  def project do
    [
      app: :einops,
      version: @version,
      elixir: "~> 1.17",
      name: "Einops",
      description: "Small, pattern-based tensor transformations for Nx",
      source_url: @source_url,
      package: [
        licenses: ["MIT"],
        links: %{"GitHub" => @source_url},
        files:
          ~w(lib examples bench/run.exs mix.exs .formatter.exs README.md BENCHMARKS.md CHANGELOG.md TESTING.md LICENSE)
      ],
      docs: [
        main: "readme",
        source_ref: "v#{@version}",
        extras: ["README.md", "CHANGELOG.md", "TESTING.md", "BENCHMARKS.md"]
      ],
      deps: [
        {:nx, "~> 1.0.0"},
        {:benchee, "~> 1.5.1", only: :dev, runtime: false},
        {:ex_doc, "~> 0.40.5", only: :dev, runtime: false}
      ],
      test_ignore_filters: [
        "test/fixtures/reference_cases.exs",
        "test/fixtures/boolean_cases.exs",
        "test/fixtures/parse_shape_cases.exs",
        "test/fixtures/gradient_cases.exs"
      ]
    ]
  end

  @spec application() :: keyword()
  def application, do: []
end
