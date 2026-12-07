// svj_constituent_dump.h
// ======================
// Opt-in dump of jet constituents, for tools that need particles rather than
// the per-event observables: large-radius groomed jets, their constituents and
// the muons, written as .npy arrays.  Nothing here depends on PYTHIA, so
// svj_constituent_dump_test.cc can run it on hand-built events.
//
// The objects imitate what a detector reconstructs (docs/constituent-dump.md):
//   * A decay is undone, and the decaying particle written out as stable, when
//     it gives a charged particle whose transverse impact parameter exceeds
//     d0MaxMm: such a track is not reconstructed by standard tracking.
//   * Muons at or above muonPtMin are kept out of the jets, in their own list.
//   * Jets are anti-kT, groomed with Soft-Drop.
//
// Units: GeV, mm.

#ifndef SVJ_CONSTITUENT_DUMP_H
#define SVJ_CONSTITUENT_DUMP_H

#include "fastjet/ClusterSequence.hh"
#include <cmath>
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

namespace svjdump {

// One entry of the event record, in the generator's units.
struct TruthParticle {
  int    pdgId   = 0;
  int    charge3 = 0;      // three times the electric charge
  double px = 0, py = 0, pz = 0, e = 0;   // GeV
  double xProd = 0, yProd = 0;            // production vertex, mm
  int    decayedMother = -1;   // index of the decayed hadron or tau this
                               // particle descends from most directly;
                               // -1 for a particle not produced in a decay
  bool   isFinal = false;
};

struct DumpSelection {
  double jetR                 = 1.0;
  double softDropZCut         = 0.1;
  double softDropBeta         = 1.0;
  double jetPtMin             = 100.0;  // groomed jet pT > jetPtMin
  double jetAbsEtaMax         = 2.5;    // groomed jet |eta| < jetAbsEtaMax
  double constituentPtMin     = 0.5;    // constituent pT > constituentPtMin
  double constituentAbsEtaMax = 2.5;    // constituent |eta| < constituentAbsEtaMax
  double muonPtMin            = 7.0;    // muon pT >= muonPtMin leaves the jets
  double muonAbsEtaMax        = 2.5;    // listed muons have |eta| < muonAbsEtaMax
  double d0MaxMm              = 5.0;    // decays giving |d0| > d0MaxMm are undone
  int    minJets              = 2;      // events with fewer selected jets are not dumped
};

// Everything dumped for the events of one generator thread, flattened: events
// own consecutive jets and muons, jets own consecutive constituents.
struct DumpBuffers {
  std::vector<int32_t> eventRow;          // (E, 3): row in the TSV, n jets, n muons
  std::vector<float>   jet;               // (J, 4): pT, eta, phi, mass (groomed)
  std::vector<int32_t> jetNConstituents;  // (J,)
  std::vector<float>   constituent;       // (C, 5): pT, eta, phi, E, d0 [mm]
  std::vector<int32_t> constituentId;     // (C, 2): PDG id, three times the charge
  std::vector<float>   muon;              // (M, 4): pT, eta, phi, d0 [mm]
  std::vector<int32_t> muonCharge;        // (M,)
};

// Transverse impact parameter [mm] with respect to the beam line, of a
// straight track of transverse momentum (px, py) through (xProd, yProd).
// ATLAS sign convention: d0 = (y_v p_x - x_v p_y) / pT, so a track that
// leaves a vertex on the +x axis towards +y has d0 < 0.
inline double transverseImpactParameter(double px, double py,
                                        double xProd, double yProd) {
  const double pt = std::sqrt(px * px + py * py);
  return pt > 0.0 ? (yProd * px - xProd * py) / pt : 0.0;
}

// Flags (one per particle) of the final state once displaced decays are
// undone.  Starting from the generator's final state: while some charged
// final particle has |d0| > d0MaxMm and descends from a decay, that decay is
// undone -- every final particle descending from the decayed mother is
// removed and the mother becomes final.  The mother is then tested in turn,
// so a cascade is undone as far up as needed.
inline std::vector<char> finalAfterUndoingDisplacedDecays(
    const std::vector<TruthParticle>& particles, double d0MaxMm) {
  const int nParticles = static_cast<int>(particles.size());
  std::vector<char> isFinalNow(nParticles);
  for (int i = 0; i < nParticles; ++i) isFinalNow[i] = particles[i].isFinal;

  auto descendsFrom = [&particles](int particle, int ancestor) {
    for (int up = particles[particle].decayedMother; up >= 0;
         up = particles[up].decayedMother)
      if (up == ancestor) return true;
    return false;
  };

  bool undidADecay = true;
  while (undidADecay) {
    undidADecay = false;
    for (int i = 0; i < nParticles; ++i) {
      const TruthParticle& p = particles[i];
      if (!isFinalNow[i] || p.charge3 == 0 || p.decayedMother < 0) continue;
      if (std::fabs(transverseImpactParameter(p.px, p.py, p.xProd, p.yProd))
          <= d0MaxMm) continue;
      const int mother = p.decayedMother;
      for (int j = 0; j < nParticles; ++j)
        if (isFinalNow[j] && descendsFrom(j, mother)) isFinalNow[j] = 0;
      isFinalNow[mother] = 1;
      undidADecay = true;
    }
  }
  return isFinalNow;
}

// Soft-Drop: recluster the jet's constituents with Cambridge/Aachen, then
// walk back through the clustering, at each step dropping the softer branch
// unless  min(pT1, pT2) / (pT1 + pT2) > zCut * (DeltaR_12 / jetR)^beta.
// Returns the first branch pair that passes, or the last single particle.
inline fastjet::PseudoJet softDrop(const fastjet::PseudoJet& jet, double jetR,
                                   double zCut, double beta) {
  // The radius only needs to exceed any distance inside the jet: all the
  // constituents then end up in one Cambridge/Aachen jet.
  fastjet::JetDefinition caDefinition(fastjet::cambridge_algorithm, 1000.0);
  auto* caSequence = new fastjet::ClusterSequence(jet.constituents(), caDefinition);
  // A jet has at least one constituent, so there is exactly one such jet.
  fastjet::PseudoJet branch = caSequence->inclusive_jets()[0];
  // The sequence now lives as long as a jet refers to it; FastJet only allows
  // this call once such a jet exists.
  caSequence->delete_self_when_unused();
  fastjet::PseudoJet harder, softer;
  while (branch.has_parents(harder, softer)) {
    if (harder.pt() < softer.pt()) std::swap(harder, softer);
    const double momentumSharing = softer.pt() / (harder.pt() + softer.pt());
    const double angle = harder.delta_R(softer);
    if (momentumSharing > zCut * std::pow(angle / jetR, beta)) return branch;
    branch = harder;
  }
  return branch;
}

// Build the dump of one event and append it to `buffers`.
//
// particles : the whole event record
// selection : cuts and jet definition
// tsvRow    : stored with the event, so the dump can be joined to the
//             observables
// Returns false, appending nothing, if the event has fewer than
// selection.minJets selected jets.
inline bool appendDumpEvent(const std::vector<TruthParticle>& particles,
                            const DumpSelection& selection, int tsvRow,
                            DumpBuffers& buffers) {
  const std::vector<char> isFinalNow =
      finalAfterUndoingDisplacedDecays(particles, selection.d0MaxMm);

  std::vector<fastjet::PseudoJet> clusteringInputs;
  std::vector<int> listedMuons;
  for (int i = 0; i < static_cast<int>(particles.size()); ++i) {
    if (!isFinalNow[i]) continue;
    const TruthParticle& p = particles[i];
    const int absId = std::abs(p.pdgId);
    // Neutrinos and the stable dark-sector particles leave no signal.
    if (absId == 12 || absId == 14 || absId == 16 || absId == 51 || absId == 53)
      continue;
    fastjet::PseudoJet momentum(p.px, p.py, p.pz, p.e);
    if (absId == 13 && momentum.pt() >= selection.muonPtMin) {
      if (std::fabs(momentum.eta()) < selection.muonAbsEtaMax)
        listedMuons.push_back(i);
      continue;
    }
    momentum.set_user_index(i);
    clusteringInputs.push_back(momentum);
  }

  fastjet::JetDefinition jetDefinition(fastjet::antikt_algorithm, selection.jetR);
  fastjet::ClusterSequence sequence(clusteringInputs, jetDefinition);
  std::vector<fastjet::PseudoJet> groomedJets;
  for (const fastjet::PseudoJet& ungroomed : sequence.inclusive_jets()) {
    fastjet::PseudoJet groomed = softDrop(ungroomed, selection.jetR,
                                          selection.softDropZCut,
                                          selection.softDropBeta);
    if (groomed.pt() > selection.jetPtMin &&
        std::fabs(groomed.eta()) < selection.jetAbsEtaMax)
      groomedJets.push_back(groomed);
  }
  if (static_cast<int>(groomedJets.size()) < selection.minJets) return false;
  groomedJets = fastjet::sorted_by_pt(groomedJets);

  buffers.eventRow.push_back(tsvRow);
  buffers.eventRow.push_back(static_cast<int32_t>(groomedJets.size()));
  buffers.eventRow.push_back(static_cast<int32_t>(listedMuons.size()));

  for (const fastjet::PseudoJet& groomed : groomedJets) {
    int nKept = 0;
    for (const fastjet::PseudoJet& c : fastjet::sorted_by_pt(groomed.constituents())) {
      if (!(c.pt() > selection.constituentPtMin &&
            std::fabs(c.eta()) < selection.constituentAbsEtaMax)) continue;
      const TruthParticle& p = particles[c.user_index()];
      const double d0 = p.charge3 != 0
          ? transverseImpactParameter(p.px, p.py, p.xProd, p.yProd) : 0.0;
      for (double value : {c.pt(), c.eta(), c.phi_std(), c.e(), d0})
        buffers.constituent.push_back(static_cast<float>(value));
      buffers.constituentId.push_back(p.pdgId);
      buffers.constituentId.push_back(p.charge3);
      ++nKept;
    }
    for (double value : {groomed.pt(), groomed.eta(), groomed.phi_std(), groomed.m()})
      buffers.jet.push_back(static_cast<float>(value));
    buffers.jetNConstituents.push_back(nKept);
  }

  for (int i : listedMuons) {
    const TruthParticle& p = particles[i];
    const fastjet::PseudoJet momentum(p.px, p.py, p.pz, p.e);
    for (double value : {momentum.pt(), momentum.eta(), momentum.phi_std(),
                         transverseImpactParameter(p.px, p.py, p.xProd, p.yProd)})
      buffers.muon.push_back(static_cast<float>(value));
    buffers.muonCharge.push_back(p.charge3 / 3);
  }
  return true;
}

// Append the events of `other`, shifting their TSV rows by tsvRowOffset: each
// generator thread numbers its own rows from 0, and the TSV concatenates the
// threads in order.
inline void appendBuffers(DumpBuffers& all, const DumpBuffers& other,
                          int tsvRowOffset) {
  for (size_t i = 0; i < other.eventRow.size(); ++i)
    all.eventRow.push_back(other.eventRow[i] + (i % 3 == 0 ? tsvRowOffset : 0));
  all.jet.insert(all.jet.end(), other.jet.begin(), other.jet.end());
  all.jetNConstituents.insert(all.jetNConstituents.end(),
                              other.jetNConstituents.begin(),
                              other.jetNConstituents.end());
  all.constituent.insert(all.constituent.end(), other.constituent.begin(),
                         other.constituent.end());
  all.constituentId.insert(all.constituentId.end(), other.constituentId.begin(),
                           other.constituentId.end());
  all.muon.insert(all.muon.end(), other.muon.begin(), other.muon.end());
  all.muonCharge.insert(all.muonCharge.end(), other.muonCharge.begin(),
                        other.muonCharge.end());
}

// Minimal .npy writer (format 1.0, little-endian, C order).  `columns` = 0
// writes a 1-D array, otherwise shape (values.size() / columns, columns).
template <class T>
inline void writeNpy(const std::string& path, const std::vector<T>& values,
                     size_t columns, const char* dtype) {
  std::string shape = columns == 0
      ? "(" + std::to_string(values.size()) + ",)"
      : "(" + std::to_string(values.size() / columns) + ", "
            + std::to_string(columns) + ")";
  std::string header = std::string("{'descr': '") + dtype +
                       "', 'fortran_order': False, 'shape': " + shape + ", }";
  // Pad so that the data start on a 64-byte boundary, as numpy expects.
  const size_t unpadded = 10 + header.size() + 1;
  header += std::string((64 - unpadded % 64) % 64, ' ');
  header += '\n';
  const uint16_t headerLength = static_cast<uint16_t>(header.size());
  std::ofstream file(path, std::ios::binary);
  file.write("\x93NUMPY\x01\x00", 8);
  file.write(reinterpret_cast<const char*>(&headerLength), 2);
  file.write(header.data(), header.size());
  file.write(reinterpret_cast<const char*>(values.data()),
             values.size() * sizeof(T));
}

// The cross section of the generated process as one PYTHIA instance estimates
// it at the end of its run (Info::sigmaGen and Info::sigmaErr, converted from
// mb to pb).  It already contains the fraction of open resonance decay
// channels, so an unweighted event of the run stands for sigmaPb / nGenerated.
struct CrossSectionEstimate {
  double sigmaPb = 0.0;      // cross section [pb]
  double sigmaErrPb = 0.0;   // its statistical error [pb]
  int64_t nGenerated = 0;    // generated events the estimate rests on
};

// Combine the threads' independent estimates of one cross section: the mean
// weighted by generated events,  sigma = sum(n_w sigma_w) / N,  with error
// sqrt(sum((n_w err_w)^2)) / N,  N = sum(n_w).  PYTHIA's error falls as
// 1/sqrt(n), so this is the inverse-variance mean up to the threads' own
// fluctuations.  Threads without events are ignored; none at all gives zeros.
inline CrossSectionEstimate combineCrossSections(
    const std::vector<CrossSectionEstimate>& perThread) {
  CrossSectionEstimate combined;
  double weightedSigmaPb = 0.0, weightedErrSquared = 0.0;
  for (const CrossSectionEstimate& estimate : perThread) {
    if (estimate.nGenerated <= 0) continue;
    const double n = static_cast<double>(estimate.nGenerated);
    combined.nGenerated += estimate.nGenerated;
    weightedSigmaPb     += n * estimate.sigmaPb;
    weightedErrSquared  += (n * estimate.sigmaErrPb) * (n * estimate.sigmaErrPb);
  }
  if (combined.nGenerated > 0) {
    const double nTotal = static_cast<double>(combined.nGenerated);
    combined.sigmaPb    = weightedSigmaPb / nTotal;
    combined.sigmaErrPb = std::sqrt(weightedErrSquared) / nTotal;
  }
  return combined;
}

// Write the dump as <prefix>_<array>.npy.
//
// counters     : n events requested, n generated, n TSV rows, n dumped -- the
//                acceptance of the dump selection is n dumped / n generated.
// crossSection : if given, also written as <prefix>_cross_section.npy, two
//                doubles: cross section [pb] and its statistical error [pb].
inline void writeDump(const std::string& prefix, const DumpBuffers& buffers,
                      const std::vector<int64_t>& counters,
                      const CrossSectionEstimate* crossSection = nullptr) {
  if (crossSection != nullptr)
    writeNpy(prefix + "_cross_section.npy",
             std::vector<double>{crossSection->sigmaPb, crossSection->sigmaErrPb},
             0, "<f8");
  writeNpy(prefix + "_event.npy", buffers.eventRow, 3, "<i4");
  writeNpy(prefix + "_jet.npy", buffers.jet, 4, "<f4");
  writeNpy(prefix + "_jet_n_constituents.npy", buffers.jetNConstituents, 0, "<i4");
  writeNpy(prefix + "_constituent.npy", buffers.constituent, 5, "<f4");
  writeNpy(prefix + "_constituent_id.npy", buffers.constituentId, 2, "<i4");
  writeNpy(prefix + "_muon.npy", buffers.muon, 4, "<f4");
  writeNpy(prefix + "_muon_charge.npy", buffers.muonCharge, 0, "<i4");
  writeNpy(prefix + "_counters.npy", counters, 0, "<i8");
}

}  // namespace svjdump

#endif
