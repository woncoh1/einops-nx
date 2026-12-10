defmodule Einops.Benchmarks do
  @moduledoc false

  @sizes [
    {"small", {2, 8, 16}},
    {"medium", {8, 64, 128}},
    {"large", {16, 128, 512}}
  ]
  @compiler [compiler: Nx.Defn.Evaluator]
  @defaults [warmup: 1.0, time: 3.0, memory_time: 1.0]

  def run(args) do
    {options, rest} =
      OptionParser.parse!(args,
        strict: [
          check: :boolean,
          output: :string,
          warmup: :float,
          time: :float,
          memory_time: :float
        ]
      )

    if rest != [], do: Mix.raise("Unexpected arguments: #{inspect(rest)}")
    if Mix.env() != :dev, do: Mix.raise("Run benchmarks with MIX_ENV=dev.")

    unless Code.ensure_loaded?(JSON) and function_exported?(JSON, :encode!, 1) do
      Mix.raise("Benchmark reports require Elixir 1.18+; use the pinned mise toolchain.")
    end

    timing = Keyword.merge(@defaults, Keyword.take(options, Keyword.keys(@defaults)))

    for {name, seconds} <- timing do
      if seconds < 0 or (name == :time and seconds == 0) do
        Mix.raise("#{name} must be nonnegative; time must be positive.")
      end
    end

    output = Keyword.get(options, :output, "bench/output")
    check? = Keyword.get(options, :check, false)

    unless check? do
      for file <- ["results.csv", "environment.json"] do
        if File.exists?(Path.join(output, file)) do
          Mix.raise("Results already exist in #{output}; choose a new --output directory.")
        end
      end
    end

    Nx.default_backend(Nx.BinaryBackend)

    cases =
      for {size, shape} <- @sizes,
          input = Nx.iota(shape, type: :f32) |> Nx.divide(1024),
          alternate = Nx.add(input, 0.5),
          spec <- specifications() do
        prepare(Map.merge(spec, %{size: size, input: input, alternate: alternate}))
      end

    jobs = Map.new(Enum.flat_map(cases, &tensor_jobs/1) ++ metadata_jobs())
    IO.puts("Correctness passed: 15 tensor cases (two inputs each), 3 metadata cases.")
    IO.puts("#{map_size(jobs)} benchmark scenarios ready.")

    unless check? do
      started_at = DateTime.utc_now() |> DateTime.to_iso8601()

      suite =
        Benchee.run(jobs,
          warmup: timing[:warmup],
          time: timing[:time],
          memory_time: timing[:memory_time],
          parallel: 1,
          exclude_outliers: false,
          measure_function_call_overhead: false,
          formatters: [{Benchee.Formatters.Console, comparison: false}]
        )

      write_results(suite, output, timing, started_at, args)
    end
  end

  defp specifications do
    [
      %{
        name: "reshape",
        operation: :rearrange,
        pattern: "b t c -> b (t c)",
        axes: [],
        native: fn x ->
          {b, t, c} = Nx.shape(x)
          Nx.reshape(x, {b, t * c})
        end
      },
      %{
        name: "split_heads",
        operation: :rearrange,
        pattern: "b t (h d) -> b h t d",
        axes: [h: 4],
        native: fn x ->
          {b, t, c} = Nx.shape(x)
          x |> Nx.reshape({b, t, 4, div(c, 4)}) |> Nx.transpose(axes: [0, 2, 1, 3])
        end
      },
      %{
        name: "permute_merge",
        operation: :rearrange,
        pattern: "b t c -> t (b c)",
        axes: [],
        native: fn x ->
          {b, t, c} = Nx.shape(x)
          x |> Nx.transpose(axes: [1, 0, 2]) |> Nx.reshape({t, b * c})
        end
      },
      %{
        name: "repeat",
        operation: :repeat,
        pattern: "b t c -> b t (c copies)",
        axes: [copies: 2],
        native: fn x ->
          {b, t, c} = Nx.shape(x)
          x |> Nx.reshape({b, t, c, 1}) |> Nx.broadcast({b, t, c, 2}) |> Nx.reshape({b, t, c * 2})
        end
      },
      %{
        name: "mean",
        operation: :reduce,
        pattern: "b t c -> b c",
        axes: [],
        native: fn x -> Nx.mean(x, axes: [1]) end
      }
    ]
  end

  defp prepare(spec) do
    %{operation: operation, pattern: pattern, axes: axes, native: native} = spec

    einops =
      case operation do
        :rearrange -> fn x -> Einops.rearrange(x, pattern, axes) end
        :repeat -> fn x -> Einops.repeat(x, pattern, axes) end
        :reduce -> fn x -> Einops.reduce(x, pattern, :mean, axes) end
      end

    template = Nx.to_template(spec.input)
    compiled_einops = Nx.Defn.compile(einops, [template], @compiler)
    compiled_native = Nx.Defn.compile(native, [template], @compiler)

    # Changed values with the same shape also guard against captured input constants.
    for input <- [spec.input, spec.alternate] do
      expected = native.(input)

      for actual <- [einops.(input), compiled_einops.(input), compiled_native.(input)] do
        assert_tensor!(actual, expected, spec)
      end
    end

    context = %{operation: operation, pattern: pattern, axes: axes, shape: Nx.shape(spec.input)}
    plan = Einops.Plan.new(context)
    _parsed = Einops.Pattern.transformation(context)

    if plan.output_shape != Nx.shape(native.(spec.input)) do
      Mix.raise("Unexpected plan shape for #{spec.name}/#{spec.size}")
    end

    Map.merge(spec, %{
      einops: einops,
      compiled_einops: compiled_einops,
      compiled_native: compiled_native,
      template: template,
      context: context
    })
  end

  defp assert_tensor!(actual, expected, spec) do
    metadata = [:shape, :type, :names, :vectorized_axes]

    same_values? =
      if spec.operation == :reduce do
        Nx.all_close(actual, expected, atol: 1.0e-5, rtol: 1.0e-5) |> Nx.to_number() == 1
      else
        Nx.to_binary(actual) == Nx.to_binary(expected)
      end

    unless Map.take(actual, metadata) == Map.take(expected, metadata) and same_values? and
             match?(%Nx.BinaryBackend{}, actual.data) do
      Mix.raise("Benchmark mismatch for #{spec.name}/#{spec.size}")
    end
  end

  defp tensor_jobs(spec) do
    %{name: name, size: size, input: input, template: template, context: context} = spec

    paired =
      for {implementation, eager, compiled} <- [
            {"einops", spec.einops, spec.compiled_einops},
            {"nx", spec.native, spec.compiled_native}
          ],
          {phase, job} <- [
            {"eager", fn -> eager.(input) end},
            {"compiled", fn -> compiled.(input) end}
          ] do
        {"#{name}/#{size}/#{phase}/#{implementation}", job}
      end

    # Rank/pattern work uses the medium shape; all sizes have the same rank.
    diagnostics =
      if size == "medium" do
        compile_jobs =
          for {implementation, fun} <- [{"einops", spec.einops}, {"nx", spec.native}] do
            {"#{name}/#{size}/compile/#{implementation}",
             fn -> Nx.Defn.compile(fun, [template], @compiler) end}
          end

        compile_jobs ++
          [
            {"#{name}/#{size}/parse/einops", fn -> Einops.Pattern.transformation(context) end},
            {"#{name}/#{size}/parse_and_plan/einops", fn -> Einops.Plan.new(context) end}
          ]
      else
        []
      end

    paired ++ diagnostics
  end

  defp metadata_jobs do
    for {size, shape} <- @sizes,
        template = Nx.template(shape, :f32),
        einops = fn -> Einops.parse_shape(template, "b ... c") end,
        native = fn ->
          {b, _t, c} = Nx.shape(template)
          %{"b" => b, "c" => c}
        end,
        {implementation, job} <- [{"einops", einops}, {"nx", native}] do
      if job.() != native.(), do: Mix.raise("Metadata mismatch for #{size}")
      {"parse_shape/#{size}/metadata/#{implementation}", job}
    end
  end

  defp write_results(suite, output, timing, started_at, args) do
    columns =
      ~w(case size phase implementation mean_ns median_ns p99_ns std_dev_ns std_dev_ratio samples heap_mean_bytes heap_median_bytes heap_samples)

    rows =
      suite.scenarios
      |> Enum.sort_by(& &1.job_name)
      |> Enum.map(fn scenario ->
        time = scenario.run_time_data.statistics
        heap = scenario.memory_usage_data.statistics

        String.split(scenario.job_name, "/") ++
          [
            time.average,
            time.median,
            time.percentiles[99],
            time.std_dev,
            time.std_dev_ratio,
            time.sample_size,
            heap.average,
            heap.median,
            heap.sample_size
          ]
      end)

    csv = Enum.map_join([columns | rows], "\n", &Enum.map_join(&1, ",", fn v -> csv_cell(v) end))
    File.mkdir_p!(output)
    File.write!(Path.join(output, "results.csv"), csv <> "\n", [:exclusive])

    source_files = ["bench/run.exs", "mix.exs", "mix.lock" | Path.wildcard("lib/**/*.ex")]

    metadata = %{
      "started_at_utc" => started_at,
      "finished_at_utc" => DateTime.utc_now() |> DateTime.to_iso8601(),
      "arguments" => args,
      "source_revision" => git(["rev-parse", "HEAD"]),
      "working_tree_dirty" => git(["status", "--porcelain"]) not in [nil, ""],
      "source_sha256" =>
        Map.new(source_files, fn path ->
          {path, :crypto.hash(:sha256, File.read!(path)) |> Base.encode16(case: :lower)}
        end),
      "system" => suite.system |> Map.from_struct() |> Map.update!(:os, &Atom.to_string/1),
      "schedulers_online" => System.schedulers_online(),
      "cpu_quota" => read_optional("/sys/fs/cgroup/cpu.max"),
      "memory_limit" => read_optional("/sys/fs/cgroup/memory.max"),
      "mix_env" => Atom.to_string(Mix.env()),
      "versions" =>
        Map.new([:nx, :benchee], fn app ->
          Application.load(app)
          {Atom.to_string(app), Application.spec(app, :vsn) |> to_string()}
        end),
      "backend" => "Nx.BinaryBackend",
      "compiler" => "Nx.Defn.Evaluator",
      "type" => "f32",
      "shapes" => Map.new(@sizes, fn {size, shape} -> {size, Tuple.to_list(shape)} end),
      "configuration" =>
        Map.merge(Map.new(timing), %{
          parallel: 1,
          exclude_outliers: false,
          measure_function_call_overhead: false,
          max_sample_size: 1_000_000
        }),
      "scenario_count" => length(rows),
      "memory_metric" => "BEAM process heap allocations; excludes off-heap tensor payloads"
    }

    File.write!(Path.join(output, "environment.json"), JSON.encode!(metadata) <> "\n", [
      :exclusive
    ])

    IO.puts("Saved results.csv and environment.json in #{output}")
  end

  defp csv_cell(nil), do: ""
  defp csv_cell(value), do: "\"" <> String.replace(to_string(value), "\"", "\"\"") <> "\""

  defp git(args) do
    if System.find_executable("git") do
      case System.cmd("git", args, stderr_to_stdout: true) do
        {value, 0} -> String.trim(value)
        _ -> nil
      end
    end
  end

  defp read_optional(path) do
    case File.read(path) do
      {:ok, value} -> String.trim(value)
      _ -> nil
    end
  end
end

Einops.Benchmarks.run(System.argv())
