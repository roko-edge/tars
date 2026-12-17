module epilogue
  import npu_pkg::*;
(
    input  logic                        clk,
    input  logic                        rst,
    input  logic                        valid_in,
    input  logic signed          [63:0] pe_acc,
    input  logic signed          [31:0] b,
    input  logic signed          [31:0] w0,
    input  npu_pkg::activation_t        act_fn,
    output logic signed          [31:0] out,
    output logic                        valid_out
);
  function automatic signed [31:0] safe_64_to_32(input logic signed [63:0] x);
    safe_64_to_32 = (x == 64'(signed'(x[31:0]))) ? x[31:0]
                  : (x[63] ? npu_pkg::Q8_24_MIN : npu_pkg::Q8_24_MAX);
  endfunction

  function automatic signed [31:0] safe_96_to_32(input logic signed [95:0] x);
    safe_96_to_32 = (x == 96'(signed'(x[31:0]))) ? x[31:0]
                  : (x[95] ? npu_pkg::Q8_24_MIN : npu_pkg::Q8_24_MAX);
  endfunction

  logic signed [95:0] prod_r;
  logic signed [31:0] scaled_r;
  logic        [ 1:0] pipe_v;

  always_ff @(posedge clk) begin
    if (rst) pipe_v <= 2'b00;
    else pipe_v <= {pipe_v[0], valid_in};

    prod_r   <= 96'(pe_acc) * 96'(w0);
    scaled_r <= safe_96_to_32(prod_r >>> 24);
  end

  logic signed [31:0] z;
  assign z         = safe_64_to_32(64'(scaled_r) + 64'(b));
  assign valid_out = pipe_v[1];

  always_comb begin
    unique case (act_fn)
      RELU:    out = z[31] ? 32'sd0 : z;
      default: out = z;
    endcase
  end
endmodule
