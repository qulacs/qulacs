#include <gtest/gtest.h>

#include <cppsim/gate_factory.hpp>
#include <cppsim/state.hpp>
#include <memory>

namespace {
void expect_ptree_round_trip(const QuantumGateBase& original) {
    const auto pt = original.to_ptree();
    const std::unique_ptr<QuantumGateBase> restored(gate::from_ptree(pt));
    ASSERT_NE(restored, nullptr);
    EXPECT_EQ(pt, restored->to_ptree());
}
}  // namespace

TEST(GatePtreeTest, StateReflection) {
    QuantumState state(1);
    state.set_computational_basis(1);
    const ClsStateReflectionGate gate(&state);
    expect_ptree_round_trip(gate);
}

TEST(GatePtreeTest, Probabilistic) {
    const std::unique_ptr<QuantumGateBase> x_gate(gate::X(0));
    const QuantumGate_Probabilistic gate({0.75}, {x_gate.get()});
    expect_ptree_round_trip(gate);
}

TEST(GatePtreeTest, CPTP) {
    const std::unique_ptr<QuantumGateBase> x_gate(gate::X(0));
    const QuantumGate_CPTP gate({x_gate.get()});
    expect_ptree_round_trip(gate);
}

TEST(GatePtreeTest, CP) {
    const std::unique_ptr<QuantumGateBase> x_gate(gate::X(0));
    const QuantumGate_CP gate({x_gate.get()}, true, false, true);
    expect_ptree_round_trip(gate);
}

TEST(GatePtreeTest, NoisyEvolution) {
    Observable hamiltonian(1), collapse_operator(1);
    hamiltonian.add_operator(1.0, "I 0");
    collapse_operator.add_operator(0.5, "I 0");
    const ClsNoisyEvolution gate(&hamiltonian, {&collapse_operator}, 0.1, 0.01);
    expect_ptree_round_trip(gate);
}

TEST(GatePtreeTest, NoisyEvolutionFast) {
    Observable hamiltonian(1), collapse_operator(1);
    hamiltonian.add_operator(1.0, "I 0");
    collapse_operator.add_operator(0.5, "I 0");
    const ClsNoisyEvolution_fast gate(&hamiltonian, {&collapse_operator}, 0.1);
    expect_ptree_round_trip(gate);
}
