"""Generate INT8 byte-count fixtures from an unmodified GEMMul8 v3.5.7 checkout."""
from pathlib import Path
import subprocess
import sys
import tempfile

root = Path(sys.argv[1]) / "src/oz2"


def section(name, start, stop):
    source = (root / name).read_text()
    begin = source.index(start)
    return source[begin:source.index(stop, begin)]


# Keep the numerical bodies intact. Replace device-only includes with host types.
source = """
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <cassert>
using std::size_t;
namespace gemmul8 {
enum class Backend { INT8, FP8 };
namespace common {
enum class MatMulKind { Gemm, Trtrmm };
constexpr bool isCUDA=true;
template<Backend> using low_t=int8_t;
template<Backend, bool C> using mid_t=std::conditional_t<C,int16_t,int8_t>;
template<Backend> using hi_t=int32_t;
namespace fp8_plan {
int modulus(unsigned,unsigned,bool,bool);
struct Entry { unsigned products; };
Entry get(int);
unsigned complex_parts(int,bool);
}
"""
source += section("common/common.hpp","inline constexpr size_t PAD_SIZE","static inline void *align")
source += """
namespace table {
template<Backend, unsigned I, bool C> inline constexpr int32_t moduli=0;
"""
source += section("common/table.hpp","// INT8 real: moduli","// FP8 real: moduli")
source += section("common/table.hpp","inline constexpr int32_t moduli_int8[","// 2^32 / moduli")
source += """
template<Backend B,bool C> unsigned num_mat(unsigned n){static_assert(B==Backend::INT8);return n;}
}
"""
source += section("common/crt_group_plan.hpp","inline constexpr bool use_grouped_crt","template <Backend BACKEND, unsigned N")
source += "} namespace oz2::core {\n"
source += section("core/product_workspace.hpp","template <Backend BACKEND, bool Complex","} // namespace")
source += section("core/worksize.hpp","template <bool is_Complex, Backend BACKEND","template <bool COMPLEX, Backend BACKEND")
source += """
}}
using namespace gemmul8;
template<bool C> void run(size_t m,size_t n,size_t k,unsigned count,unsigned flags){
    size_t a,b;
    size_t total=oz2::core::workSize<C,Backend::INT8,common::MatMulKind::Gemm>(
        m,n,k,count,flags&2,flags&4,&a,&b,flags&1);
    std::cout<<C<<" "<<m<<" "<<n<<" "<<k<<" "<<count<<" "<<flags<<" "<<a<<" "<<b<<" "<<total<<"\\n";
}
int main(){
    size_t shapes[][3]={{0,0,0},{1,1,1},{255,257,256},{256,256,257},{257,3,511},
                        {8192,8192,1},{8192,8193,17},{13312,10101,100}};
    for(auto &s:shapes) for(unsigned count=2;count<=20;count++) for(unsigned flags=0;flags<8;flags++){
        run<false>(s[0],s[1],s[2],count,flags);
        run<true>(s[0],s[1],s[2],count,flags);
    }
}
"""
with tempfile.TemporaryDirectory() as tmp:
    exe = Path(tmp) / "reference"
    subprocess.run(["c++", "-std=c++17", "-x", "c++", "-", "-o", exe],
                   input=source, text=True, check=True)
    subprocess.run([exe], check=True)
