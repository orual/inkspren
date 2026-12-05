{
  description = "erisinky";
  inputs.nixpkgs.url = "github:NixOS/nixpkgs/2786a2a72088ecf32aea5b3ec52099e6a7cff78f";

  outputs = {nixpkgs, ...}: let
    inherit (nixpkgs) lib;
    systems = ["x86_64-linux" "aarch64-darwin"];
    forSystems = f: lib.genAttrs systems (system: f system nixpkgs.legacyPackages.${system});
  in {
    devShells = forSystems (system: pkgs: let
      colab = pkgs.writeShellScriptBin "colab" (
        ''
          export UV_PYTHON_PREFERENCE=only-system
          export UV_PYTHON=${pkgs.python3}/bin/python3
        ''
        + lib.optionalString (system == "x86_64-linux") ''
          export LD_LIBRARY_PATH="${lib.makeLibraryPath [pkgs.stdenv.cc.cc pkgs.zlib]}''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        ''
        + ''
          exec ${pkgs.uv}/bin/uv --no-config tool run --from google-colab-cli==0.8.0 colab "$@"
        ''
      );
    in
      {
        colab = pkgs.mkShell {
          packages = [pkgs.python3 pkgs.git pkgs.openssh colab];
        };
        default = pkgs.mkShell ({
            packages =
              [pkgs.python3 pkgs.uv pkgs.cargo pkgs.rustc colab]
              ++ lib.optionals (system == "x86_64-linux") [
                pkgs.rocmPackages.hipcc
                pkgs.rocmPackages.clr
                pkgs.rocmPackages.rocprofiler-sdk
                pkgs.rocmPackages.rocm-smi
              ];
          }
          // lib.optionalAttrs (system == "x86_64-linux") {
            ROCM_PATH = "${pkgs.rocmPackages.clr}";
          });
      }
      // lib.optionalAttrs (system == "x86_64-linux") (let
        # CUDA is unfree; only these shells evaluate it.
        unfree = import nixpkgs {
          inherit system;
          config.allowUnfree = true;
        };
        cuda = unfree.cudaPackages_12_9;
        cudaShell = extra:
          (pkgs.mkShell.override {stdenv = cuda.backendStdenv;}) {
            packages = [pkgs.cargo pkgs.rustc pkgs.pkg-config pkgs.python3 cuda.cuda_nvcc cuda.cuda_cudart cuda.cuda_nvrtc] ++ extra;
            NVCC = "${cuda.cuda_nvcc}/bin/nvcc";
            # cudarc loads libcuda (NixOS driver path) and libnvrtc at runtime. Set
            # INK_CUDA_ARCHS (e.g. sm_86) to build for one GPU instead of every supported SM.
            shellHook = ''
              export LD_LIBRARY_PATH=/run/opengl-driver/lib:${lib.makeLibraryPath [cuda.cuda_nvrtc cuda.cuda_cudart]}''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
            '';
          };
      in {
        cuda = cudaShell [];
        cuda-profile = cudaShell [cuda.nsight_systems cuda.nsight_compute cuda.cuda_cuobjdump cuda.cuda_nvdisasm];
        iq3 = pkgs.mkShell {
          packages = with pkgs.rocmPackages; [pkgs.cargo pkgs.rustc hipcc clr hipblas hipblas-common rocblas];
          ROCM_PATH = "${pkgs.rocmPackages.clr}";
          INK_IQ3_RUNTIME_LIBS = lib.makeLibraryPath [pkgs.stdenv.cc.cc pkgs.rocmPackages.clr];
        };
      }));
    formatter = forSystems (_: pkgs: pkgs.alejandra);
  };
}
