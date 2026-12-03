defmodule Einops.Error do
  @moduledoc """
  A pattern, shape, or argument error raised by an `Einops` operation.

  The exception retains the original call in these fields:

    * `operation` — `:rearrange`, `:reduce`, `:repeat`, or `:parse_shape`.
    * `pattern` — the supplied pattern, including an invalid non-string value.
    * `shape` — the tensor's ordinary shape, or `:unknown` for a non-tensor input.
    * `axes` — the supplied length arguments; `[]` for `Einops.parse_shape/2`.
    * `reason` — a description of the validation failure.

  `message` combines the reason and call context for display. Axis indexes in
  diagnostics are zero-based. Validation runs eagerly for ordinary calls and
  during tracing for `Nx.Defn` calls.
  """

  defexception [:message, :operation, :pattern, :shape, :axes, :reason]

  @typedoc "The validation failure and the original arguments that produced it."
  @type t :: %__MODULE__{
          message: String.t(),
          operation: :rearrange | :reduce | :repeat | :parse_shape,
          pattern: term(),
          shape: tuple() | :unknown,
          axes: term(),
          reason: String.t()
        }

  @typedoc false
  @type context :: %{
          operation: atom(),
          pattern: term(),
          shape: tuple() | :unknown,
          axes: term()
        }

  @doc false
  @spec fail!(context(), String.t()) :: no_return()
  def fail!(context, reason) do
    message = """
    #{reason}

    Operation: #{context.operation}
    Pattern:   #{inspect(context.pattern)}
    Shape:     #{inspect(context.shape)}
    Axes:      #{inspect(context.axes)}
    """

    raise __MODULE__,
      message: String.trim_trailing(message),
      operation: context.operation,
      pattern: context.pattern,
      shape: context.shape,
      axes: context.axes,
      reason: reason
  end
end
