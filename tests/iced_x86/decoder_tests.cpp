#include "test_utils.hpp"

#include "iced_x86/decoder.hpp"
#include "iced_x86/decoder_options.hpp"
#include "iced_x86/mnemonic.hpp"

#include <cstdint>
#include <vector>

namespace {

// Decodes one instruction. Returns an invalid instruction if the decoder reported an error.
iced_x86::Instruction decode_one(const std::vector<std::uint8_t>& bytes, std::uint32_t bitness = 64,
                                 iced_x86::DecoderOptions::Value options = iced_x86::DecoderOptions::NONE,
                                 std::uint64_t ip = 0x1000) {
    iced_x86::Decoder decoder(bitness, bytes, ip, options);
    auto decoded = decoder.decode();
    if (!decoded.has_value()) {
        return iced_x86::Instruction{};
    }
    test::require_eq(static_cast<std::uint32_t>(bytes.size()), decoded->length(), "instruction length");
    return *decoded;
}

void require_code(iced_x86::Code expected, const std::vector<std::uint8_t>& bytes, const char* what,
                  std::uint32_t bitness = 64,
                  iced_x86::DecoderOptions::Value options = iced_x86::DecoderOptions::NONE) {
    test::require_eq(expected, decode_one(bytes, bitness, options).code(), what);
}

} // namespace

ICED_TEST(decoder_decodes_instruction_stream_and_tracks_state) {
    const std::vector<std::uint8_t> stream = {
        0x48, 0x89, 0xD8, // mov rax,rbx
        0x90,             // nop
        0xEB, 0xFE        // jmp short $-0
    };

    iced_x86::Decoder decoder(64, stream, 0x1000);
    test::require(decoder.can_decode(), "decoder should have data");
    test::require_eq(static_cast<std::size_t>(0), decoder.position(), "initial decoder position");

    auto first = decoder.decode();
    test::require(first.has_value(), "decode first failed");
    test::require_eq(iced_x86::Mnemonic::MOV, first->mnemonic(), "first mnemonic");
    test::require_eq(static_cast<std::size_t>(3), decoder.position(), "position after first decode");

    auto second = decoder.decode();
    test::require(second.has_value(), "decode second failed");
    test::require_eq(iced_x86::Mnemonic::NOP, second->mnemonic(), "second mnemonic");
    test::require_eq(static_cast<std::size_t>(4), decoder.position(), "position after second decode");

    auto third = decoder.decode();
    test::require(third.has_value(), "decode third failed");
    test::require_eq(iced_x86::Mnemonic::JMP, third->mnemonic(), "third mnemonic");
    test::require_eq(stream.size(), decoder.position(), "position at end");
    test::require(!decoder.can_decode(), "decoder should be at end");
}

ICED_TEST(decoder_reports_error_on_truncated_instruction) {
    const std::vector<std::uint8_t> truncated = {0xE8, 0x01, 0x02}; // incomplete rel32
    iced_x86::Decoder decoder(64, truncated, 0x2000);
    auto decoded = decoder.decode();
    test::require(!decoded.has_value(), "decode should fail on truncated bytes");
    test::require(decoded.error().ip >= 0x2000ull, "decode error ip should be within instruction range");
    test::require(decoded.error().ip <= 0x2000ull + truncated.size(), "decode error ip should be within input range");
    test::require(decoded.error().error != iced_x86::DecoderError::NONE, "decode error code should not be NONE");
}

ICED_TEST(decoder_reconfigure_reuses_instance) {
    const std::vector<std::uint8_t> first = {0x90};
    const std::vector<std::uint8_t> second = {0x48, 0x89, 0xD8};

    iced_x86::Decoder decoder(64, first, 0x3000);
    auto first_decoded = decoder.decode();
    test::require(first_decoded.has_value(), "decode first sequence failed");
    test::require_eq(iced_x86::Mnemonic::NOP, first_decoded->mnemonic(), "first sequence mnemonic");

    decoder.reconfigure(second, 0x4000);
    test::require_eq(static_cast<std::size_t>(0), decoder.position(), "position should reset on reconfigure");
    test::require_eq(0x4000ull, decoder.ip(), "ip should update on reconfigure");
    auto second_decoded = decoder.decode();
    test::require(second_decoded.has_value(), "decode second sequence failed");
    test::require_eq(iced_x86::Mnemonic::MOV, second_decoded->mnemonic(), "second sequence mnemonic");
}

ICED_TEST(decoder_set_position_rewinds_stream) {
    const std::vector<std::uint8_t> stream = {0x90, 0x90, 0x90};
    iced_x86::Decoder decoder(64, stream, 0x5000);

    auto first = decoder.decode();
    test::require(first.has_value(), "decode first nop failed");
    test::require_eq(static_cast<std::size_t>(1), decoder.position(), "position after first nop");

    decoder.set_position(0);
    test::require_eq(static_cast<std::size_t>(0), decoder.position(), "position after rewind");

    auto rewound = decoder.decode();
    test::require(rewound.has_value(), "decode rewound nop failed");
    test::require_eq(iced_x86::Mnemonic::NOP, rewound->mnemonic(), "rewound mnemonic");
}

ICED_TEST(decoder_decodes_evex_vpaddb_masked) {
    const std::vector<std::uint8_t> bytes = {0x62, 0xF1, 0x75, 0x09, 0xFC, 0xC2};
    iced_x86::Decoder decoder(64, bytes, 0x6000);
    auto decoded = decoder.decode();
    test::require(decoded.has_value(), "decode EVEX vpaddb failed");
    test::require_eq(iced_x86::Code::EVEX_VPADDB_XMM_K1Z_XMM_XMMM128, decoded->code(), "EVEX vpaddb code");
    test::require_eq(static_cast<std::size_t>(bytes.size()), decoder.position(), "position after EVEX vpaddb");
    test::require(!decoder.can_decode(), "decoder should be at end after EVEX vpaddb");
}

// Regression: in 64-bit mode PUSH imm has no 32-bit form. The operand size defaults to 64
// (a 0x66 prefix selects the 16-bit form), so `68 id` must decode to PUSHQ_IMM32 (8-byte push,
// IMMEDIATE32TO64) and `6A ib` to PUSHQ_IMM8 (IMMEDIATE8TO64) -- not the 32-bit PUSHD_* variants.
// The C++ port's OpCodeHandler_PushIz / OpCodeHandler_PushIb2 previously indexed codes[operand_size]
// without forcing the 64-bit stack-operand default, so they mis-decoded these as PUSHD_* in long
// mode (upstream icedland/iced legacy.rs forces code64 for is64b_mode && operand_size != Size16).
ICED_TEST(decoder_push_imm_defaults_to_64bit_operand_in_long_mode) {
    // 64-bit: push imm32  -> PUSHQ_IMM32 / IMMEDIATE32TO64
    {
        const std::vector<std::uint8_t> bytes = {0x68, 0x82, 0x3b, 0xb0, 0x9e};
        iced_x86::Decoder decoder(64, bytes, 0x1000);
        auto d = decoder.decode();
        test::require(d.has_value(), "decode push imm32 (64-bit)");
        test::require_eq(iced_x86::Code::PUSHQ_IMM32, d->code(), "68 id in 64-bit -> PUSHQ_IMM32");
        test::require_eq(iced_x86::OpKind::IMMEDIATE32TO64, d->op0_kind(), "push imm32 op0 kind");
        test::require_eq(static_cast<std::uint32_t>(5), d->length(), "push imm32 length");
    }
    // 64-bit: push imm8   -> PUSHQ_IMM8 / IMMEDIATE8TO64
    {
        const std::vector<std::uint8_t> bytes = {0x6a, 0x05};
        iced_x86::Decoder decoder(64, bytes, 0x1000);
        auto d = decoder.decode();
        test::require(d.has_value(), "decode push imm8 (64-bit)");
        test::require_eq(iced_x86::Code::PUSHQ_IMM8, d->code(), "6A ib in 64-bit -> PUSHQ_IMM8");
        test::require_eq(iced_x86::OpKind::IMMEDIATE8TO64, d->op0_kind(), "push imm8 op0 kind");
    }
    // 64-bit + 0x66 prefix: push imm16 -> PUSH_IMM16
    {
        const std::vector<std::uint8_t> bytes = {0x66, 0x68, 0x34, 0x12};
        iced_x86::Decoder decoder(64, bytes, 0x1000);
        auto d = decoder.decode();
        test::require(d.has_value(), "decode push imm16 (64-bit,66)");
        test::require_eq(iced_x86::Code::PUSH_IMM16, d->code(), "66 68 in 64-bit -> PUSH_IMM16");
    }
    // 32-bit: unchanged -> PUSHD_IMM32
    {
        const std::vector<std::uint8_t> bytes = {0x68, 0x82, 0x3b, 0xb0, 0x9e};
        iced_x86::Decoder decoder(32, bytes, 0x1000);
        auto d = decoder.decode();
        test::require(d.has_value(), "decode push imm32 (32-bit)");
        test::require_eq(iced_x86::Code::PUSHD_IMM32, d->code(), "68 id in 32-bit -> PUSHD_IMM32");
    }
    // 32-bit: unchanged -> PUSHD_IMM8
    {
        const std::vector<std::uint8_t> bytes = {0x6a, 0x05};
        iced_x86::Decoder decoder(32, bytes, 0x1000);
        auto d = decoder.decode();
        test::require(d.has_value(), "decode push imm8 (32-bit)");
        test::require_eq(iced_x86::Code::PUSHD_IMM8, d->code(), "6A ib in 32-bit -> PUSHD_IMM8");
    }
}

// The expected values of the tests below were taken from the Rust decoder (icedland/iced).

ICED_TEST(decoder_decodes_xop_instructions) {
    using iced_x86::Code;
    using iced_x86::Register;

    auto vpcomb = decode_one({0x8F, 0xC8, 0x28, 0xCC, 0xFA, 0xF1}); // vpcomb xmm7,xmm10,xmm10,0F1h
    test::require_eq(Code::XOP_VPCOMB_XMM_XMM_XMMM128_IMM8, vpcomb.code(), "vpcomb code");
    test::require_eq(Register::XMM7, vpcomb.op0_register(), "vpcomb op0");
    test::require_eq(Register::XMM10, vpcomb.op1_register(), "vpcomb op1");
    test::require_eq(Register::XMM10, vpcomb.op2_register(), "vpcomb op2");
    test::require_eq(static_cast<std::uint8_t>(0xF1), vpcomb.immediate8(), "vpcomb imm8");

    auto vpcmov = decode_one({0x8F, 0x68, 0x08, 0xA2, 0xF2, 0x8F}); // vpcmov xmm14,xmm14,xmm2,xmm8
    test::require_eq(Code::XOP_VPCMOV_XMM_XMM_XMMM128_XMM, vpcmov.code(), "vpcmov code");
    test::require_eq(Register::XMM14, vpcmov.op0_register(), "vpcmov op0");
    test::require_eq(Register::XMM14, vpcmov.op1_register(), "vpcmov op1");
    test::require_eq(Register::XMM2, vpcmov.op2_register(), "vpcmov op2");
    test::require_eq(Register::XMM8, vpcmov.op3_register(), "vpcmov op3");

    auto blcfill = decode_one({0x8F, 0x89, 0x08, 0x01, 0xCC}); // blcfill r14d,r12d
    test::require_eq(Code::XOP_BLCFILL_R32_RM32, blcfill.code(), "blcfill code");
    test::require_eq(Register::R14_D, blcfill.op0_register(), "blcfill op0");
    test::require_eq(Register::R12_D, blcfill.op1_register(), "blcfill op1");

    // bextr esp,[rbx-0CA82960h],0E8CA0218h
    auto bextr = decode_one({0x8F, 0xEA, 0x78, 0x10, 0xA3, 0xA0, 0xD6, 0x57, 0xF3, 0x18, 0x02, 0xCA, 0xE8});
    test::require_eq(Code::XOP_BEXTR_R32_RM32_IMM32, bextr.code(), "bextr code");
    test::require_eq(Register::RBX, bextr.memory_base(), "bextr memory base");
    test::require_eq(0xFFFFFFFFF357D6A0ull, bextr.memory_displacement64(), "bextr displacement");
    test::require_eq(0xE8CA0218u, bextr.immediate32(), "bextr imm32");

    require_code(Code::XOP_VPHADDBW_XMM_XMMM128, {0x8F, 0xE9, 0x78, 0xC1, 0xF4}, "vphaddbw xmm6,xmm4");
    // 8F /0 is still POP r/m
    require_code(Code::POP_RM64, {0x8F, 0xC0}, "pop rax");
}

ICED_TEST(decoder_decodes_3dnow_instructions) {
    using iced_x86::Code;
    using iced_x86::Register;

    auto pfadd = decode_one({0x0F, 0x0F, 0xC1, 0x9E}); // pfadd mm0,mm1
    test::require_eq(Code::D3_NOW_PFADD_MM_MMM64, pfadd.code(), "pfadd code");
    test::require_eq(Register::MM0, pfadd.op0_register(), "pfadd op0");
    test::require_eq(Register::MM1, pfadd.op1_register(), "pfadd op1");

    auto pswapd = decode_one({0x0F, 0x0F, 0x08, 0xBB}); // pswapd mm1,[rax]
    test::require_eq(Code::D3_NOW_PSWAPD_MM_MMM64, pswapd.code(), "pswapd code");
    test::require_eq(Register::MM1, pswapd.op0_register(), "pswapd op0");
    test::require_eq(iced_x86::OpKind::MEMORY, pswapd.op1_kind(), "pswapd op1 kind");
    test::require_eq(Register::RAX, pswapd.memory_base(), "pswapd memory base");

    require_code(Code::INVALID, {0x0F, 0x0F, 0xC1, 0xFF}, "unknown 3DNow! opcode");
    // PFRCPV is a Cyrix instruction and it's not available in 64-bit mode
    require_code(Code::INVALID, {0x0F, 0x0F, 0xC1, 0x86}, "pfrcpv without the CYRIX option", 32);
    require_code(Code::INVALID, {0x0F, 0x0F, 0xC1, 0x86}, "pfrcpv in 64-bit mode", 64, iced_x86::DecoderOptions::CYRIX);
    require_code(Code::D3_NOW_PFRCPV_MM_MMM64, {0x0F, 0x0F, 0xC1, 0x86}, "pfrcpv", 32, iced_x86::DecoderOptions::CYRIX);
}

ICED_TEST(decoder_handles_mandatory_and_rep_prefixes) {
    using iced_x86::Code;

    // F3/F2 is part of the opcode, it's not a REP/REPNE prefix
    auto movss = decode_one({0xF3, 0x0F, 0x10, 0xC1});
    test::require_eq(Code::MOVSS_XMM_XMMM32, movss.code(), "movss code");
    test::require(!movss.has_rep_prefix() && !movss.has_repne_prefix(), "movss has no rep prefix");

    auto pause = decode_one({0xF3, 0x90});
    test::require_eq(Code::PAUSE, pause.code(), "pause code");
    test::require(!pause.has_rep_prefix(), "pause has no rep prefix");

    auto wbnoinvd = decode_one({0xF3, 0x0F, 0x09});
    test::require_eq(Code::WBNOINVD, wbnoinvd.code(), "wbnoinvd code");
    test::require(!wbnoinvd.has_rep_prefix(), "wbnoinvd has no rep prefix");

    auto wbinvd = decode_one({0xF3, 0x0F, 0x09}, 64, iced_x86::DecoderOptions::NO_WBNOINVD);
    test::require_eq(Code::WBINVD, wbinvd.code(), "wbinvd code (NO_WBNOINVD)");
    test::require(wbinvd.has_rep_prefix(), "wbinvd keeps the rep prefix");

    // The prefix is a real REP prefix
    auto xsha1 = decode_one({0xF3, 0x0F, 0xA6, 0xC8});
    test::require_eq(Code::XSHA1_64, xsha1.code(), "xsha1 code");
    test::require(xsha1.has_rep_prefix(), "xsha1 has a rep prefix");

    // The last F2/F3 prefix wins
    auto repne_movsb = decode_one({0xF3, 0xF2, 0xA4});
    test::require(!repne_movsb.has_rep_prefix() && repne_movsb.has_repne_prefix(), "F3 F2 movsb is repne");
    auto rep_movsb = decode_one({0xF2, 0xF3, 0xA4});
    test::require(rep_movsb.has_rep_prefix() && !rep_movsb.has_repne_prefix(), "F2 F3 movsb is rep");

    require_code(Code::PTWRITE_RM32, {0xF3, 0x0F, 0xAE, 0xE7}, "ptwrite edi");
    require_code(Code::INVALID, {0x66, 0xF3, 0x0F, 0xAE, 0xE7}, "ptwrite with a 66h prefix");
}

ICED_TEST(decoder_allows_lock_cmpxchg8b_and_cmpxchg16b) {
    using iced_x86::Code;

    auto cmpxchg8b = decode_one({0xF0, 0x0F, 0xC7, 0x0F}); // lock cmpxchg8b [rdi]
    test::require_eq(Code::CMPXCHG8B_M64, cmpxchg8b.code(), "lock cmpxchg8b code");
    test::require(cmpxchg8b.has_lock_prefix(), "cmpxchg8b has a lock prefix");

    auto cmpxchg16b = decode_one({0xF0, 0x48, 0x0F, 0xC7, 0x0F}); // lock cmpxchg16b [rdi]
    test::require_eq(Code::CMPXCHG16B_M128, cmpxchg16b.code(), "lock cmpxchg16b code");
    test::require(cmpxchg16b.has_lock_prefix(), "cmpxchg16b has a lock prefix");
}

ICED_TEST(decoder_selects_operand_and_address_sizes) {
    using iced_x86::Code;
    using iced_x86::Register;

    // The destination is a 32-bit register even if the source is 16 bits
    auto crc32 = decode_one({0x66, 0xF2, 0x0F, 0x38, 0xF1, 0xCB}); // crc32 ecx,bx
    test::require_eq(Code::CRC32_R32_RM16, crc32.code(), "crc32 code");
    test::require_eq(Register::ECX, crc32.op0_register(), "crc32 op0");
    test::require_eq(Register::BX, crc32.op1_register(), "crc32 op1");

    // The address size selects the counter register
    require_code(Code::JRCXZ_REL8_64, {0xE3, 0x00}, "jrcxz");
    require_code(Code::JECXZ_REL8_64, {0x67, 0xE3, 0x00}, "jecxz (64-bit mode)");
    require_code(Code::JECXZ_REL8_32, {0xE3, 0x00}, "jecxz (32-bit mode)", 32);
    require_code(Code::JCXZ_REL8_32, {0x67, 0xE3, 0x00}, "jcxz (32-bit mode)", 32);

    // 67h makes it EIP-relative
    auto mov = decode_one({0x67, 0x8B, 0x05, 0x10, 0x00, 0x00, 0x00}); // mov eax,[eip+10h]
    test::require_eq(Code::MOV_R32_RM32, mov.code(), "mov code");
    test::require_eq(Register::EIP, mov.memory_base(), "mov memory base");
    test::require_eq(0x1017ull, mov.memory_displacement64(), "mov displacement");

    auto vmaskmovdqu = decode_one({0xC5, 0xF9, 0xF7, 0xCB}); // vmaskmovdqu xmm1,xmm3
    test::require_eq(Code::VEX_VMASKMOVDQU_R_DI_XMM_XMM, vmaskmovdqu.code(), "vmaskmovdqu code");
    test::require_eq(iced_x86::OpKind::MEMORY_SEG_RDI, vmaskmovdqu.op0_kind(), "vmaskmovdqu op0 kind");
    test::require_eq(Register::XMM1, vmaskmovdqu.op1_register(), "vmaskmovdqu op1");
    test::require_eq(Register::XMM3, vmaskmovdqu.op2_register(), "vmaskmovdqu op2");
}

ICED_TEST(decoder_scales_evex_compressed_displacements) {
    using iced_x86::Code;

    auto full = decode_one({0x62, 0xF1, 0x74, 0x48, 0x58, 0x40, 0x01}); // vaddps zmm0,zmm1,[rax+40h]
    test::require_eq(Code::EVEX_VADDPS_ZMM_K1Z_ZMM_ZMMM512B32_ER, full.code(), "vaddps code");
    test::require_eq(0x40ull, full.memory_displacement64(), "vaddps displacement (N = 64)");
    test::require(!full.is_broadcast(), "vaddps isn't a broadcast");

    auto bcst = decode_one({0x62, 0xF1, 0x74, 0x58, 0x58, 0x40, 0x01}); // vaddps zmm0,zmm1,dword bcst [rax+4]
    test::require_eq(Code::EVEX_VADDPS_ZMM_K1Z_ZMM_ZMMM512B32_ER, bcst.code(), "vaddps bcst code");
    test::require_eq(0x4ull, bcst.memory_displacement64(), "vaddps bcst displacement (N = 4)");
    test::require(bcst.is_broadcast(), "vaddps is a broadcast");

    auto scalar = decode_one({0x62, 0xF5, 0x76, 0x08, 0x7B, 0x40, 0x01}); // vcvtusi2sh xmm0,xmm1,dword ptr [rax+4]
    test::require_eq(Code::EVEX_VCVTUSI2SH_XMM_XMM_RM32_ER, scalar.code(), "vcvtusi2sh code");
    test::require_eq(0x4ull, scalar.memory_displacement64(), "vcvtusi2sh displacement (N = 4)");
}

ICED_TEST(decoder_rejects_invalid_operands) {
    using iced_x86::Code;

    // Only CR0, CR2, CR3, CR4 and CR8 exist
    require_code(Code::MOV_CR_R64, {0x0F, 0x22, 0xC0}, "mov cr0,rax");
    require_code(Code::INVALID, {0x0F, 0x22, 0xC8}, "mov cr1,rax");
    require_code(Code::MOV_CR_R64, {0x0F, 0x22, 0xC8}, "mov cr1,rax (NO_INVALID_CHECK)", 64,
                 iced_x86::DecoderOptions::NO_INVALID_CHECK);

    // The index register and the other vector registers must be different registers
    require_code(Code::VEX_VPGATHERDD_XMM_VM32X_XMM, {0xC4, 0xE2, 0x69, 0x90, 0x04, 0x08},
                 "vpgatherdd xmm0,[rax+xmm1],xmm2");
    require_code(Code::INVALID, {0xC4, 0xE2, 0x79, 0x90, 0x04, 0x00}, "vpgatherdd xmm0,[rax+xmm0],xmm0");

    // Zeroing-masking requires an opmask register
    require_code(Code::EVEX_VADDPS_XMM_K1Z_XMM_XMMM128B32, {0x62, 0xF1, 0x74, 0x89, 0x58, 0xC2},
                 "vaddps xmm0{k1}{z},xmm1,xmm2");
    require_code(Code::INVALID, {0x62, 0xF1, 0x74, 0x88, 0x58, 0xC2}, "vaddps xmm0{z},xmm1,xmm2");

    // The destination must not be one of the source registers
    require_code(Code::EVEX_VFMULCSH_XMM_K1Z_XMM_XMMM32_ER, {0x62, 0xF6, 0x76, 0x08, 0xD7, 0xC2},
                 "vfmulcsh xmm0,xmm1,xmm2");
    require_code(Code::INVALID, {0x62, 0xF6, 0x76, 0x08, 0xD7, 0xC9}, "vfmulcsh xmm1,xmm1,xmm1");

    // There are only 8 opmask registers and VEX.L must be 0
    require_code(Code::VEX_KMOVW_KR_KM16, {0xC5, 0xF8, 0x90, 0xCA}, "kmovw k1,k2");
    require_code(Code::INVALID, {0xC5, 0x78, 0x90, 0xCA}, "kmovw with VEX.R");
    require_code(Code::INVALID, {0xC5, 0xFC, 0x90, 0xCA}, "kmovw with VEX.L = 1");
}
